#include "tracking/cone_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <Eigen/LU>

#include "tracking/hungarian.hpp"

namespace tracking {

namespace {

inline constexpr double FORBIDDEN_COST = 1.0e9;

// Maps a known ConeColor to its evidence array index [0..3], or -1 for Unknown.
int32_t color_to_evidence_index(perception::ConeColor color) noexcept {
    switch (color) {
        case perception::ConeColor::Blue:
            return 0;
        case perception::ConeColor::Yellow:
            return 1;
        case perception::ConeColor::Orange:
            return 2;
        case perception::ConeColor::BigOrange:
            return 3;
        case perception::ConeColor::Unknown:
            return -1;
    }
    return -1;
}

// Accumulates confidence-weighted color evidence and resolves the dominant cone color.
void update_track_color(
    ConeTrack& track,
    perception::ConeColor obs_color,
    float confidence
) noexcept {
    const int32_t idx = color_to_evidence_index(obs_color);
    if (idx >= 0) {
        track.color_evidence[static_cast<size_t>(idx)] +=
            std::max(0.1, static_cast<double>(confidence));
    }

    double best_score = 0.0;
    int32_t best_idx = -1;
    for (int32_t i = 0; i < 4; ++i) {
        const double score = track.color_evidence[static_cast<size_t>(i)];
        if (score > best_score) {
            best_score = score;
            best_idx = i;
        }
    }

    if (best_idx == 0) {
        track.color = perception::ConeColor::Blue;
    } else if (best_idx == 1) {
        track.color = perception::ConeColor::Yellow;
    } else if (best_idx == 2) {
        track.color = perception::ConeColor::Orange;
    } else if (best_idx == 3) {
        track.color = perception::ConeColor::BigOrange;
    }
}

// Computes additive cost penalty for color compatibility, returning FORBIDDEN_COST when incompatible.
double compute_color_penalty(
    const ConeTrack& track,
    const mapping::LocalConeObservation& obs,
    const ConeTrackerConfig& config
) noexcept {
    if (track.color == perception::ConeColor::Unknown ||
        obs.color == perception::ConeColor::Unknown) {
        return config.unknown_color_penalty;
    }
    if (track.color == obs.color) {
        return 0.0;
    }

    // Small orange and big orange gate cones share hue and can toggle near the height boundary.
    const bool both_orange =
        (track.color == perception::ConeColor::Orange ||
         track.color == perception::ConeColor::BigOrange) &&
        (obs.color == perception::ConeColor::Orange ||
         obs.color == perception::ConeColor::BigOrange);
    if (both_orange) {
        return config.orange_variant_penalty;
    }

    // Disallow conflicting colors (e.g. Blue vs Yellow) when either track or detection is confident.
    if (track.state == TrackState::Confirmed || obs.confidence >= 0.50f) {
        return FORBIDDEN_COST;
    }
    return 2.0;
}

// Returns true if the predicted 2D ground position lies inside the camera's forward field of view:
// $$ X_v > X_{\text{cam}} + x_{\text{margin}}, \quad |\text{atan2}(Y_v - Y_{\text{cam}}, X_v - X_{\text{cam}}) - \psi_{\text{cam}}| \le \frac{\text{HFOV}}{2} + \psi_{\text{margin}} $$
bool is_within_camera_fov(
    const utils::Position2d& pos,
    const mapping::CameraCalibration& calibration,
    const ConeTrackerConfig& config
) noexcept {
    const utils::Length cam_x = utils::x(calibration.position);
    const utils::Length cam_y = utils::y(calibration.position);
    const utils::Length dx = utils::x(pos) - cam_x;
    const utils::Length dy = utils::y(pos) - cam_y;

    if (dx <= config.fov_min_x_margin) {
        return false;
    }

    const double bearing_rad = std::atan2(utils::siValue(dy), utils::siValue(dx));
    const double yaw_rad = utils::siValue(calibration.yaw);
    const double half_fov_rad =
        0.5 * utils::siValue(calibration.hfov) + utils::siValue(config.fov_half_angle_margin);

    return std::abs(bearing_rad - yaw_rad) <= half_fov_rad;
}

// Predicts a single track forward by dt using a damped constant-velocity state transition:
// $$ F = \begin{bmatrix} 1 & 0 & \Delta t & 0 \\ 0 & 1 & 0 & \Delta t \\ 0 & 0 & \gamma & 0 \\ 0 & 0 & 0 & \gamma \end{bmatrix}, \quad P_{k|k-1} = F P_{k-1} F^\top + Q(\Delta t, r) $$
void predict_track_state(
    ConeTrack& track,
    double dt_s,
    const ConeTrackerConfig& config
) noexcept {
    const double gamma =
        (track.missed_frames > 0) ? config.coasting_velocity_damping : 1.0;

    Eigen::Vector4d state_vec;
    state_vec.head<2>() = utils::siValue(track.position);
    state_vec.tail<2>() = utils::siValue(track.velocity);

    Eigen::Matrix4d f_mat = Eigen::Matrix4d::Identity();
    f_mat(0, 2) = dt_s;
    f_mat(1, 3) = dt_s;
    f_mat(2, 2) = gamma;
    f_mat(3, 3) = gamma;

    const Eigen::Vector4d pred_state = f_mat * state_vec;

    // Range-dependent lateral acceleration variance models unmeasured ego yaw acceleration $\sigma_{\ddot{\psi}} r$.
    const double range_m = std::max(1.0, state_vec.head<2>().norm());
    const double sigma_ax = config.longitudinal_accel_sigma_mps2;
    const double sigma_ay = std::hypot(
        config.lateral_accel_sigma_mps2,
        config.yaw_accel_sigma_rads2 * range_m
    );

    const double dt2 = dt_s * dt_s;
    const double dt3 = dt2 * dt_s;
    const double q_pos_x = (1.0 / 3.0) * dt3 * sigma_ax * sigma_ax + 1.0e-3;
    const double q_pos_y = (1.0 / 3.0) * dt3 * sigma_ay * sigma_ay + 1.0e-3;
    const double q_cross_x = 0.5 * dt2 * sigma_ax * sigma_ax;
    const double q_cross_y = 0.5 * dt2 * sigma_ay * sigma_ay;
    const double q_vel_x = dt_s * sigma_ax * sigma_ax;
    const double q_vel_y = dt_s * sigma_ay * sigma_ay;

    Eigen::Matrix4d q_mat = Eigen::Matrix4d::Zero();
    q_mat(0, 0) = q_pos_x;
    q_mat(1, 1) = q_pos_y;
    q_mat(0, 2) = q_cross_x;
    q_mat(2, 0) = q_cross_x;
    q_mat(1, 3) = q_cross_y;
    q_mat(3, 1) = q_cross_y;
    q_mat(2, 2) = q_vel_x;
    q_mat(3, 3) = q_vel_y;

    track.state_covariance =
        (f_mat * track.state_covariance * f_mat.transpose() + q_mat).eval();
    track.position = utils::pos2d(pred_state(0), pred_state(1));
    track.predicted_position = track.position;
    track.velocity = utils::vel2d(pred_state(2), pred_state(3));
    track.covariance = utils::cov2d(track.state_covariance.topLeftCorner<2, 2>());
}

// Computes the squared Mahalanobis distance between a predicted track and a 2D ground observation:
// $$ \mathbf{r}_{ij} = \mathbf{z}_j - \hat{\mathbf{p}}_i, \quad S_{ij} = \hat{\Sigma}_i + R_j, \quad d_M(i, j) = \sqrt{\mathbf{r}_{ij}^\top S_{ij}^{-1} \mathbf{r}_{ij}} $$
double compute_mahalanobis_distance(
    const ConeTrack& track,
    const mapping::LocalConeObservation& obs
) noexcept {
    const Eigen::Vector2d residual_m =
        utils::siValue(obs.position) - utils::siValue(track.predicted_position);
    const Eigen::Matrix2d s_cov =
        utils::siValue(track.covariance) + utils::siValue(obs.covariance);
    const double det = s_cov(0, 0) * s_cov(1, 1) - s_cov(0, 1) * s_cov(1, 0);
    if (det <= 1.0e-12) {
        return FORBIDDEN_COST;
    }

    Eigen::Matrix2d s_inv;
    s_inv(0, 0) =  s_cov(1, 1) / det;
    s_inv(1, 1) =  s_cov(0, 0) / det;
    s_inv(0, 1) = -s_cov(0, 1) / det;
    s_inv(1, 0) = -s_cov(1, 0) / det;

    const double d2 = residual_m.transpose() * s_inv * residual_m;
    return std::sqrt(std::max(0.0, d2));
}

// Applies the Joseph-form Kalman measurement update to a matched track:
// $$ K = P_{k|k-1} H^\top S^{-1}, \quad \mathbf{x}_k = \hat{\mathbf{x}}_{k|k-1} + K \mathbf{r}, \quad P_k = (I - K H) P_{k|k-1} (I - K H)^\top + K R K^\top $$
void apply_kalman_update(
    ConeTrack& track,
    const mapping::LocalConeObservation& obs,
    double mahalanobis_dist,
    uint64_t current_frame,
    const ConeTrackerConfig& config
) noexcept {
    const Eigen::Vector2d z_m = utils::siValue(obs.position);
    const Eigen::Matrix2d r_cov = utils::siValue(obs.covariance);

    Eigen::Vector4d x_pred;
    x_pred.head<2>() = utils::siValue(track.predicted_position);
    x_pred.tail<2>() = utils::siValue(track.velocity);

    Eigen::Matrix<double, 2, 4> h_mat = Eigen::Matrix<double, 2, 4>::Zero();
    h_mat(0, 0) = 1.0;
    h_mat(1, 1) = 1.0;

    const Eigen::Vector2d innovation = z_m - x_pred.head<2>();
    const Eigen::Matrix2d s_cov =
        track.state_covariance.topLeftCorner<2, 2>() + r_cov;
    const Eigen::Matrix<double, 4, 2> kalman_gain =
        track.state_covariance.leftCols<2>() * s_cov.inverse();

    const Eigen::Vector4d x_upd = x_pred + kalman_gain * innovation;
    const Eigen::Matrix4d i_kh = Eigen::Matrix4d::Identity() - kalman_gain * h_mat;
    track.state_covariance = (
        i_kh * track.state_covariance * i_kh.transpose() +
        kalman_gain * r_cov * kalman_gain.transpose()
    ).eval();

    track.position = utils::pos2d(x_upd(0), x_upd(1));
    track.velocity = utils::vel2d(x_upd(2), x_upd(3));
    track.covariance = utils::cov2d(track.state_covariance.topLeftCorner<2, 2>());

    update_track_color(track, obs.color, obs.confidence);
    track.confidence = obs.confidence;
    track.latest_bbox = obs.bbox;
    track.latest_base_uv = obs.base_uv;
    track.matched_detection_id = obs.detection_id;
    track.last_mahalanobis = mahalanobis_dist;
    track.last_status = AssociationStatus::Matched;

    ++track.total_hits;
    ++track.consecutive_hits;
    track.missed_frames = 0;
    track.last_seen_frame = current_frame;

    if (track.state == TrackState::Lost ||
        track.consecutive_hits >= config.min_hits_to_confirm) {
        track.state = TrackState::Confirmed;
    }
}

// Estimates initial cone apparent velocity from active Confirmed tracks, falling back to default ego forward motion.
utils::Velocity2d estimate_initial_track_velocity(
    const std::vector<ConeTrack>& tracks,
    const ConeTrackerConfig& config
) noexcept {
    Eigen::Vector2d vel_sum = Eigen::Vector2d::Zero();
    size_t count = 0;
    for (const ConeTrack& track : tracks) {
        if (track.state == TrackState::Confirmed && track.total_hits >= 2) {
            vel_sum += utils::siValue(track.velocity);
            ++count;
        }
    }
    if (count > 0) {
        const Eigen::Vector2d mean_vel = vel_sum / static_cast<double>(count);
        return utils::vel2d(mean_vel.x(), mean_vel.y());
    }
    // In vehicle coordinates, forward car motion makes static cones move along $-X_v$.
    return utils::vel2d(-utils::siValue(config.default_ego_forward_speed), 0.0);
}

// Initializes a new Tentative ConeTrack from an unassociated LocalConeObservation.
ConeTrack create_tentative_track(
    utils::TrackId id,
    const mapping::LocalConeObservation& obs,
    const utils::Velocity2d& initial_velocity,
    uint64_t current_frame,
    const ConeTrackerConfig& config
) noexcept {
    ConeTrack track;
    track.id = id;
    track.state = (config.min_hits_to_confirm <= 1)
        ? TrackState::Confirmed
        : TrackState::Tentative;
    track.last_status = AssociationStatus::NewTrack;
    track.position = obs.position;
    track.predicted_position = obs.position;
    track.velocity = initial_velocity;
    track.covariance = obs.covariance;

    const double vel_var =
        utils::siValue(config.initial_velocity_sigma) *
        utils::siValue(config.initial_velocity_sigma);
    track.state_covariance = Eigen::Matrix4d::Zero();
    track.state_covariance.topLeftCorner<2, 2>() = utils::siValue(obs.covariance);
    track.state_covariance(2, 2) = vel_var;
    track.state_covariance(3, 3) = vel_var;

    update_track_color(track, obs.color, obs.confidence);
    track.confidence = obs.confidence;
    track.latest_bbox = obs.bbox;
    track.latest_base_uv = obs.base_uv;
    track.matched_detection_id = obs.detection_id;
    track.last_mahalanobis = 0.0;
    track.total_hits = 1;
    track.consecutive_hits = 1;
    track.missed_frames = 0;
    track.created_frame = current_frame;
    track.last_seen_frame = current_frame;
    return track;
}

} // namespace

const char* track_state_to_label(TrackState state) noexcept {
    switch (state) {
        case TrackState::Tentative:
            return "TENT";
        case TrackState::Confirmed:
            return "CONF";
        case TrackState::Lost:
            return "LOST";
    }
    return "TENT";
}

const char* association_status_to_label(AssociationStatus status) noexcept {
    switch (status) {
        case AssociationStatus::Matched:
            return "MATCH";
        case AssociationStatus::NewTrack:
            return "NEW";
        case AssociationStatus::AmbiguousRejected:
            return "AMB";
        case AssociationStatus::Coasting:
            return "COAST";
        case AssociationStatus::OutOfFov:
            return "FOV_EXIT";
    }
    return "NEW";
}

ConeTracker::ConeTracker(
    const mapping::CameraCalibration& calibration,
    const ConeTrackerConfig& config
)
    : calibration(calibration),
      config(config) {}

void ConeTracker::reset() noexcept {
    this->active_tracks.clear();
    this->frame_counter = 0;
}

const std::vector<ConeTrack>& ConeTracker::tracks() const noexcept {
    return this->active_tracks;
}

TrackingResult ConeTracker::update(
    const std::vector<mapping::LocalConeObservation>& observations,
    utils::Duration dt
) {
    ++this->frame_counter;
    const uint64_t current_frame = this->frame_counter;
    const double dt_s = std::clamp(utils::siValue(dt), 1.0e-3, 0.5);

    // 1. Save previous matched positions for Stage 2 relative pose estimation and predict tracks forward.
    for (ConeTrack& track : this->active_tracks) {
        if (track.missed_frames == 0) {
            track.prev_matched_position = track.position;
        } else {
            track.prev_matched_position.reset();
        }
        track.matched_detection_id.reset();
        predict_track_state(track, dt_s, this->config);
    }

    const size_t num_tracks = this->active_tracks.size();
    const size_t num_obs = observations.size();

    // 2. Build gated Mahalanobis + color cost matrix (rows = active tracks, cols = current observations).
    Eigen::MatrixXd maha_matrix = Eigen::MatrixXd::Constant(
        static_cast<Eigen::Index>(num_tracks),
        static_cast<Eigen::Index>(num_obs),
        FORBIDDEN_COST
    );
    Eigen::MatrixXd cost_matrix = Eigen::MatrixXd::Constant(
        static_cast<Eigen::Index>(num_tracks),
        static_cast<Eigen::Index>(num_obs),
        FORBIDDEN_COST
    );

    const double max_euclid_m = utils::siValue(this->config.max_association_distance);
    for (size_t i = 0; i < num_tracks; ++i) {
        const ConeTrack& track = this->active_tracks[i];
        const double state_bias = (track.state == TrackState::Confirmed)
            ? 0.0
            : (track.state == TrackState::Tentative ? 0.12 : 0.25);

        for (size_t j = 0; j < num_obs; ++j) {
            const mapping::LocalConeObservation& obs = observations[j];

            const double color_penalty = compute_color_penalty(track, obs, this->config);
            if (color_penalty >= FORBIDDEN_COST) {
                continue;
            }

            const double euclid_m = (
                utils::siValue(obs.position) - utils::siValue(track.predicted_position)
            ).norm();
            if (euclid_m > max_euclid_m) {
                continue;
            }

            const double d_maha = compute_mahalanobis_distance(track, obs);
            if (d_maha > this->config.mahalanobis_gate) {
                continue;
            }

            maha_matrix(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = d_maha;
            cost_matrix(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
                d_maha + color_penalty + state_bias;
        }
    }

    // 3. Solve global minimum-cost assignment across all gated pairs.
    const double max_valid_cost =
        this->config.mahalanobis_gate + this->config.unknown_color_penalty + 0.5;
    const std::vector<AssignmentPair> candidate_matches =
        solve_hungarian(cost_matrix, max_valid_cost);

    std::vector<uint8_t> track_matched(num_tracks, 0);
    std::vector<uint8_t> track_ambiguous(num_tracks, 0);
    std::vector<uint8_t> obs_matched(num_obs, 0);
    std::vector<uint8_t> obs_ambiguous(num_obs, 0);

    std::vector<ObservationAssociation> obs_associations(num_obs);
    for (size_t j = 0; j < num_obs; ++j) {
        obs_associations[j] = ObservationAssociation{
            .detection_id = observations[j].detection_id,
            .track_id = std::nullopt,
            .track_state = TrackState::Tentative,
            .status = AssociationStatus::NewTrack,
            .mahalanobis_distance = 0.0,
            .observation_position = observations[j].position,
            .predicted_track_position = std::nullopt,
            .bbox = observations[j].bbox,
            .base_uv = observations[j].base_uv,
            .color = observations[j].color,
            .confidence = observations[j].confidence
        };
    }

    // 4. Verify each assigned pair for ambiguity before accepting the measurement update.
    for (const AssignmentPair& pair : candidate_matches) {
        const size_t t_idx = static_cast<size_t>(pair.row);
        const size_t o_idx = static_cast<size_t>(pair.col);
        const double best_maha = maha_matrix(pair.row, pair.col);

        bool is_ambiguous = false;
        const double margin = this->config.ambiguous_mahalanobis_margin;

        // Check whether track t_idx has a second distinct observation within the ambiguity margin.
        for (size_t j = 0; j < num_obs; ++j) {
            if (j == o_idx) {
                continue;
            }
            const double alt_maha =
                maha_matrix(pair.row, static_cast<Eigen::Index>(j));
            if (alt_maha <= this->config.mahalanobis_gate &&
                std::abs(alt_maha - best_maha) < margin) {
                const double obs_sep_m = (
                    utils::siValue(observations[j].position) -
                    utils::siValue(observations[o_idx].position)
                ).norm();
                if (obs_sep_m > 0.15) {
                    is_ambiguous = true;
                    obs_ambiguous[j] = 1;
                    obs_associations[j].status = AssociationStatus::AmbiguousRejected;
                    obs_associations[j].mahalanobis_distance = alt_maha;
                    obs_associations[j].track_id = this->active_tracks[t_idx].id;
                    obs_associations[j].track_state = this->active_tracks[t_idx].state;
                    obs_associations[j].predicted_track_position =
                        this->active_tracks[t_idx].predicted_position;
                }
            }
        }

        // Check whether observation o_idx has a second active track within the ambiguity margin.
        for (size_t i = 0; i < num_tracks; ++i) {
            if (i == t_idx) {
                continue;
            }
            // Do not let a Lost track invalidate a Confirmed track match unless nearly identical.
            if (this->active_tracks[t_idx].state == TrackState::Confirmed &&
                this->active_tracks[i].state == TrackState::Lost) {
                continue;
            }
            const double alt_maha =
                maha_matrix(static_cast<Eigen::Index>(i), pair.col);
            if (alt_maha <= this->config.mahalanobis_gate &&
                std::abs(alt_maha - best_maha) < margin) {
                is_ambiguous = true;
                track_ambiguous[i] = 1;
            }
        }

        if (is_ambiguous) {
            track_ambiguous[t_idx] = 1;
            obs_ambiguous[o_idx] = 1;
            this->active_tracks[t_idx].last_mahalanobis = best_maha;
            obs_associations[o_idx].track_id = this->active_tracks[t_idx].id;
            obs_associations[o_idx].track_state = this->active_tracks[t_idx].state;
            obs_associations[o_idx].status = AssociationStatus::AmbiguousRejected;
            obs_associations[o_idx].mahalanobis_distance = best_maha;
            obs_associations[o_idx].predicted_track_position =
                this->active_tracks[t_idx].predicted_position;
            continue;
        }

        // Unambiguous match: update track state via Joseph-form Kalman filter.
        track_matched[t_idx] = 1;
        obs_matched[o_idx] = 1;
        ConeTrack& track = this->active_tracks[t_idx];
        const utils::Position2d prior_pred = track.predicted_position;
        apply_kalman_update(
            track,
            observations[o_idx],
            best_maha,
            current_frame,
            this->config
        );

        obs_associations[o_idx].track_id = track.id;
        obs_associations[o_idx].track_state = track.state;
        obs_associations[o_idx].status = AssociationStatus::Matched;
        obs_associations[o_idx].mahalanobis_distance = best_maha;
        obs_associations[o_idx].predicted_track_position = prior_pred;
        obs_associations[o_idx].color = track.color;
    }

    // 5. Handle unmatched tracks (missed detections, occlusions, ambiguous rejection, or FOV exit)
    // and prune expired Tentative or Lost tracks.
    TrackingDiagnostics diag;
    diag.frame_index = current_frame;

    std::vector<ConeTrack> surviving_tracks;
    surviving_tracks.reserve(num_tracks + num_obs);

    for (size_t i = 0; i < num_tracks; ++i) {
        ConeTrack& track = this->active_tracks[i];
        if (track_matched[i] != 0) {
            ++diag.matched_count;
            surviving_tracks.push_back(track);
            continue;
        }

        ++track.missed_frames;
        track.consecutive_hits = 0;
        const bool in_fov = is_within_camera_fov(
            track.predicted_position,
            this->calibration,
            this->config
        );

        if (track_ambiguous[i] != 0) {
            track.last_status = AssociationStatus::AmbiguousRejected;
        } else if (!in_fov) {
            track.last_status = AssociationStatus::OutOfFov;
            ++diag.out_of_fov_count;
        } else {
            track.last_status = AssociationStatus::Coasting;
            ++diag.coasting_count;
        }

        // Prune Tentative tracks that left the FOV or exceeded max_tentative_misses.
        if (track.state == TrackState::Tentative) {
            if (!in_fov || track.missed_frames > this->config.max_tentative_misses) {
                ++diag.pruned_count;
                continue;
            }
            surviving_tracks.push_back(track);
            continue;
        }

        // Confirmed tracks transition to Lost after misses_to_lost frames or upon exiting FOV.
        if (!in_fov || track.missed_frames >= this->config.misses_to_lost) {
            track.state = TrackState::Lost;
        }

        // Prune Lost tracks once they exceed max_lost_misses (or 2 misses if behind camera).
        const uint32_t max_allowed_misses = in_fov
            ? this->config.max_lost_misses
            : std::min(this->config.max_lost_misses, uint32_t{2});
        if (track.missed_frames > max_allowed_misses) {
            ++diag.pruned_count;
            continue;
        }

        surviving_tracks.push_back(track);
    }

    // 6. Spawn new Tentative tracks for unassociated, non-ambiguous observations.
    const utils::Velocity2d initial_vel =
        estimate_initial_track_velocity(surviving_tracks, this->config);

    for (size_t j = 0; j < num_obs; ++j) {
        if (obs_matched[j] != 0) {
            continue;
        }
        if (obs_ambiguous[j] != 0) {
            ++diag.ambiguous_count;
            continue;
        }

        // Guard against spawning a duplicate track if the observation still fell near an existing track gate.
        bool near_existing = false;
        for (size_t i = 0; i < num_tracks; ++i) {
            if (maha_matrix(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) <=
                this->config.mahalanobis_gate) {
                near_existing = true;
                obs_associations[j].status = AssociationStatus::AmbiguousRejected;
                obs_associations[j].track_id = this->active_tracks[i].id;
                obs_associations[j].track_state = this->active_tracks[i].state;
                obs_associations[j].mahalanobis_distance =
                    maha_matrix(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
                obs_associations[j].predicted_track_position =
                    this->active_tracks[i].predicted_position;
                ++diag.ambiguous_count;
                break;
            }
        }
        if (near_existing) {
            continue;
        }

        const utils::TrackId new_id{this->next_track_id++};
        ConeTrack new_track = create_tentative_track(
            new_id,
            observations[j],
            initial_vel,
            current_frame,
            this->config
        );
        obs_associations[j].track_id = new_id;
        obs_associations[j].track_state = new_track.state;
        obs_associations[j].status = AssociationStatus::NewTrack;
        surviving_tracks.push_back(std::move(new_track));
        ++diag.new_tracks_count;
    }

    this->active_tracks = std::move(surviving_tracks);

    for (const ConeTrack& track : this->active_tracks) {
        if (track.state == TrackState::Confirmed) {
            ++diag.confirmed_tracks;
        } else if (track.state == TrackState::Tentative) {
            ++diag.tentative_tracks;
        } else {
            ++diag.lost_tracks;
        }
    }

    return TrackingResult{
        .tracks = this->active_tracks,
        .observation_associations = std::move(obs_associations),
        .diagnostics = diag
    };
}

} // namespace tracking

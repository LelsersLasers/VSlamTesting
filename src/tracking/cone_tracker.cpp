#include "tracking/cone_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "geometry/frames.hpp"
#include "tracking/hungarian.hpp"

namespace tracking {

namespace {

// Gated Mahalanobis distance and combined assignment cost matrices for a tracking step.
struct AssociationMatrices {
    Eigen::MatrixXd maha_matrix{};
    Eigen::MatrixXd cost_matrix{};
};

// Computes additive cost penalty for color compatibility, or std::nullopt when incompatible.
[[nodiscard]] std::optional<double> compute_color_penalty(
    const ConeTrack& track,
    const mapping::LocalConeObservation& obs,
    const ConeTrackerConfig& config
) noexcept {
    return perception::compute_color_match_penalty(
        track.color,
        track.state == TrackState::Confirmed,
        obs.color,
        obs.confidence,
        perception::ColorMatchConfig{
            .unknown_color_penalty = config.unknown_color_penalty,
            .orange_variant_penalty = config.orange_variant_penalty,
            .low_confidence_color_mismatch_penalty = config.low_confidence_color_mismatch_penalty,
            .confident_color_threshold = config.confident_color_threshold
        }
    );
}

// Returns a new ConeTrack predicted forward by dt_s using a constant-velocity model:
// $$ F = \begin{bmatrix} 1 & 0 & \Delta t & 0 \\ 0 & 1 & 0 & \Delta t \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}, \quad P_{k|k-1} = F P_{k-1} F^\top + Q(\Delta t, r) $$
[[nodiscard]] ConeTrack predict_track(
    const ConeTrack& track,
    double dt_s,
    const ConeTrackerConfig& config
) noexcept {
    ConeTrack predicted = track;
    if (track.missed_frames == 0) {
        predicted.prev_matched_position = track.position;
        predicted.prev_matched_observation = track.latest_observation;
    } else {
        predicted.prev_matched_position.reset();
        predicted.prev_matched_observation.reset();
    }
    predicted.matched_detection_id.reset();

    const double gamma =
        (track.missed_frames > 0) ? config.coasting_velocity_damping : 1.0;

    const Eigen::Vector2d pos_m = utils::siValue(track.position);
    const Eigen::Vector2d vel_mps = utils::siValue(track.velocity);
    const Eigen::Vector2d pred_pos_m = pos_m + dt_s * vel_mps;
    const Eigen::Vector2d pred_vel_mps = gamma * vel_mps;

    // Keep unit velocity diagonal in F so coasting never shrinks velocity uncertainty.
    Eigen::Matrix4d f_mat = Eigen::Matrix4d::Identity();
    f_mat(0, 2) = dt_s;
    f_mat(1, 3) = dt_s;

    // Apparent acceleration of a static cone in the rotating, accelerating vehicle frame:
    // $$ \dot{\mathbf{v}}_v = -\mathbf{a}_{\text{ego}} - \dot{\boldsymbol{\omega}} \times \mathbf{p}_v - \boldsymbol{\omega} \times \mathbf{v}_v $$
    const double lon_accel = utils::siValue(config.longitudinal_accel_sigma);
    const double lat_accel = utils::siValue(config.lateral_accel_sigma);
    const double yaw_accel = utils::siValue(config.yaw_accel_sigma);
    const double yaw_rate = utils::siValue(config.yaw_rate_sigma);
    const double var_ax =
        lon_accel * lon_accel +
        (yaw_accel * pos_m.y()) * (yaw_accel * pos_m.y()) +
        (yaw_rate * vel_mps.y()) * (yaw_rate * vel_mps.y());
    const double var_ay =
        lat_accel * lat_accel +
        (yaw_accel * pos_m.x()) * (yaw_accel * pos_m.x()) +
        (yaw_rate * vel_mps.x()) * (yaw_rate * vel_mps.x());

    // Continuous-time White-Noise Acceleration (CWNA) process covariance with maneuver correlation
    // timescale $\tau_a$ [s], giving spectral density $S_a = \tau_a \sigma_a^2$ [m^2/s^3] that is
    // dimensionally exact and satisfies the FPS-invariant semigroup property $Q(\Delta t_1 + \Delta t_2)$:
    // $$ Q_{\text{CWNA}}(\Delta t) = S_a \begin{bmatrix} \frac{1}{3}\Delta t^3 & \frac{1}{2}\Delta t^2 \\ \frac{1}{2}\Delta t^2 & \Delta t \end{bmatrix} $$
    const double tau_a_s = std::max(0.0, utils::siValue(config.maneuver_correlation_time));
    const double spectral_ax = tau_a_s * var_ax;
    const double spectral_ay = tau_a_s * var_ay;
    const double dt2 = dt_s * dt_s;
    const double dt3 = dt2 * dt_s;
    const double floor_m2 = utils::siValue(config.position_process_variance_floor);

    Eigen::Matrix4d q_mat = Eigen::Matrix4d::Zero();
    q_mat(0, 0) = (1.0 / 3.0) * dt3 * spectral_ax + floor_m2;
    q_mat(1, 1) = (1.0 / 3.0) * dt3 * spectral_ay + floor_m2;
    q_mat(0, 2) = 0.5 * dt2 * spectral_ax;
    q_mat(2, 0) = q_mat(0, 2);
    q_mat(1, 3) = 0.5 * dt2 * spectral_ay;
    q_mat(3, 1) = q_mat(1, 3);
    q_mat(2, 2) = dt_s * spectral_ax;
    q_mat(3, 3) = dt_s * spectral_ay;

    predicted.state_covariance =
        (f_mat * track.state_covariance * f_mat.transpose() + q_mat).eval();
    predicted.position = utils::pos2d(pred_pos_m);
    predicted.predicted_position = predicted.position;
    predicted.velocity = utils::vel2d(pred_vel_mps);
    return predicted;
}

// Predicts all active tracks forward by dt_s without mutating the input vector.
[[nodiscard]] std::vector<ConeTrack> predict_all_tracks(
    const std::vector<ConeTrack>& tracks,
    double dt_s,
    const ConeTrackerConfig& config
) {
    std::vector<ConeTrack> predicted;
    predicted.reserve(tracks.size());
    for (const ConeTrack& track : tracks) {
        predicted.push_back(predict_track(track, dt_s, config));
    }
    return predicted;
}

// Builds the gated Mahalanobis distance matrix and total assignment cost matrix.
[[nodiscard]] AssociationMatrices build_association_matrices(
    const std::vector<ConeTrack>& predicted_tracks,
    const std::vector<mapping::LocalConeObservation>& observations,
    const ConeTrackerConfig& config
) {
    constexpr double inf = std::numeric_limits<double>::infinity();
    const auto num_rows = static_cast<Eigen::Index>(predicted_tracks.size());
    const auto num_cols = static_cast<Eigen::Index>(observations.size());

    AssociationMatrices mats{
        .maha_matrix = Eigen::MatrixXd::Constant(num_rows, num_cols, inf),
        .cost_matrix = Eigen::MatrixXd::Constant(num_rows, num_cols, inf)
    };

    const double max_euclid_m = utils::siValue(config.max_association_distance);
    for (size_t i = 0; i < predicted_tracks.size(); ++i) {
        const ConeTrack& track = predicted_tracks[i];
        const double state_bias = (track.state == TrackState::Confirmed)
            ? 0.0
            : (track.state == TrackState::Tentative
                ? config.tentative_state_cost_bias
                : config.lost_state_cost_bias);

        for (size_t j = 0; j < observations.size(); ++j) {
            const mapping::LocalConeObservation& obs = observations[j];

            const std::optional<double> color_penalty =
                compute_color_penalty(track, obs, config);
            if (!color_penalty.has_value()) {
                continue;
            }

            const Eigen::Vector2d residual_m =
                utils::siValue(obs.position) - utils::siValue(track.predicted_position);
            if (residual_m.norm() > max_euclid_m) {
                continue;
            }

            const Eigen::Matrix2d innovation_cov =
                utils::siValue(track.position_covariance()) + utils::siValue(obs.covariance);
            const std::optional<double> d_maha =
                geometry::mahalanobis_distance_2d(residual_m, innovation_cov);
            if (!d_maha.has_value() || *d_maha > config.mahalanobis_gate) {
                continue;
            }

            const auto r_idx = static_cast<Eigen::Index>(i);
            const auto c_idx = static_cast<Eigen::Index>(j);
            mats.maha_matrix(r_idx, c_idx) = *d_maha;
            mats.cost_matrix(r_idx, c_idx) = *d_maha + *color_penalty + state_bias;
        }
    }

    return mats;
}

// Applies the Joseph-form Kalman measurement update and returns the updated ConeTrack:
// $$ K = P_{k|k-1} H^\top S^{-1}, \quad \mathbf{x}_k = \hat{\mathbf{x}}_{k|k-1} + K \mathbf{r}, \quad P_k = (I - K H) P_{k|k-1} (I - K H)^\top + K R K^\top $$
[[nodiscard]] ConeTrack apply_kalman_update(
    const ConeTrack& predicted_track,
    const mapping::LocalConeObservation& obs,
    double mahalanobis_dist,
    uint64_t current_frame,
    const ConeTrackerConfig& config
) noexcept {
    ConeTrack updated = predicted_track;

    const Eigen::Vector2d z_m = utils::siValue(obs.position);
    // Condition extreme ray anisotropy so unrotated vehicle-frame prior ellipses do not trigger
    // narrow-angle cross-ray triangulation spikes or runaway radial velocity kicks during turns.
    const Eigen::Matrix2d r_cov = geometry::condition_covariance_2d(
        utils::siValue(obs.covariance),
        std::max(utils::length(1.0e-5), config.cone_base_sigma_floor),
        config.cross_ray_variance_fraction
    );

    Eigen::Vector4d x_pred;
    x_pred.head<2>() = utils::siValue(predicted_track.predicted_position);
    x_pred.tail<2>() = utils::siValue(predicted_track.velocity);

    Eigen::Matrix<double, 2, 4> h_mat = Eigen::Matrix<double, 2, 4>::Zero();
    h_mat(0, 0) = 1.0;
    h_mat(1, 1) = 1.0;

    const Eigen::Vector2d innovation = z_m - x_pred.head<2>();
    const Eigen::Matrix2d s_cov =
        predicted_track.state_covariance.topLeftCorner<2, 2>() + r_cov;
    const Eigen::Matrix<double, 4, 2> kalman_gain =
        predicted_track.state_covariance.leftCols<2>() * geometry::invert_2x2_spd(s_cov);

    const Eigen::Vector4d x_upd = x_pred + kalman_gain * innovation;
    const Eigen::Matrix4d i_kh = Eigen::Matrix4d::Identity() - kalman_gain * h_mat;
    updated.state_covariance = (
        i_kh * predicted_track.state_covariance * i_kh.transpose() +
        kalman_gain * r_cov * kalman_gain.transpose()
    ).eval();

    updated.position = utils::pos2d(x_upd(0), x_upd(1));
    updated.velocity = utils::vel2d(x_upd(2), x_upd(3));
    updated.latest_observation = obs;

    const double color_weight = std::max(
        config.min_color_evidence_weight,
        static_cast<double>(obs.confidence)
    );
    const perception::ColorEstimate color_est = perception::accumulate_color_evidence(
        predicted_track.color_evidence,
        predicted_track.color,
        obs.color,
        color_weight
    );
    updated.color_evidence = color_est.evidence;
    updated.color = color_est.dominant_color;

    updated.matched_detection_id = obs.detection_id;
    updated.last_mahalanobis = mahalanobis_dist;
    updated.last_status = AssociationStatus::Matched;

    ++updated.total_hits;
    ++updated.consecutive_hits;
    updated.missed_frames = 0;
    updated.last_seen_frame = current_frame;

    if (updated.state == TrackState::Lost ||
        updated.consecutive_hits >= config.min_hits_to_confirm) {
        updated.state = TrackState::Confirmed;
    }

    return updated;
}

// Advances an unmatched track's lifecycle state, returning std::nullopt when the track should be pruned.
[[nodiscard]] std::optional<ConeTrack> advance_unmatched_track(
    const ConeTrack& predicted_track,
    std::optional<double> ambiguous_maha,
    bool in_fov,
    const ConeTrackerConfig& config
) noexcept {
    ConeTrack next = predicted_track;
    ++next.missed_frames;
    next.consecutive_hits = 0;

    if (ambiguous_maha.has_value()) {
        next.last_mahalanobis = *ambiguous_maha;
        next.last_status = AssociationStatus::AmbiguousRejected;
    } else if (!in_fov) {
        next.last_status = AssociationStatus::OutOfFov;
    } else {
        next.last_status = AssociationStatus::Coasting;
    }

    // Prune Tentative tracks that left the FOV or exceeded max_tentative_misses.
    if (next.state == TrackState::Tentative) {
        if (!in_fov || next.missed_frames > config.max_tentative_misses) {
            return std::nullopt;
        }
        return next;
    }

    // Confirmed tracks transition to Lost after misses_to_lost frames or upon exiting FOV.
    if (!in_fov || next.missed_frames >= config.misses_to_lost) {
        next.state = TrackState::Lost;
    }

    // Prune Lost tracks once they exceed max_lost_misses (or max_out_of_fov_misses if outside FOV).
    const uint32_t max_allowed_misses = in_fov
        ? config.max_lost_misses
        : std::min(config.max_lost_misses, config.max_out_of_fov_misses);
    if (next.missed_frames > max_allowed_misses) {
        return std::nullopt;
    }

    return next;
}

// Estimates initial cone apparent velocity from active Confirmed tracks, falling back to default ego forward motion.
[[nodiscard]] utils::Velocity2d estimate_initial_track_velocity(
    const std::vector<ConeTrack>& tracks,
    const ConeTrackerConfig& config
) noexcept {
    Eigen::Vector2d vel_sum = Eigen::Vector2d::Zero();
    size_t count = 0;
    for (const ConeTrack& track : tracks) {
        if (track.state == TrackState::Confirmed &&
            track.total_hits >= config.min_hits_for_initial_velocity) {
            vel_sum += utils::siValue(track.velocity);
            ++count;
        }
    }
    if (count > 0) {
        const Eigen::Vector2d mean_vel = vel_sum / static_cast<double>(count);
        return utils::vel2d(mean_vel);
    }
    // In vehicle coordinates, forward car motion makes static cones move along $-X_v$.
    return utils::vel2d(-utils::siValue(config.default_ego_forward_speed), 0.0);
}

// Initializes a new Tentative ConeTrack from an unassociated LocalConeObservation.
[[nodiscard]] ConeTrack create_tentative_track(
    utils::TrackId id,
    const mapping::LocalConeObservation& obs,
    const utils::Velocity2d& initial_velocity,
    uint64_t current_frame,
    const ConeTrackerConfig& config
) noexcept {
    const double vel_sigma = utils::siValue(config.initial_velocity_sigma);
    const double vel_var = vel_sigma * vel_sigma;

    Eigen::Matrix4d state_cov = Eigen::Matrix4d::Zero();
    state_cov.topLeftCorner<2, 2>() = utils::siValue(obs.covariance);
    state_cov(2, 2) = vel_var;
    state_cov(3, 3) = vel_var;

    const double color_weight = std::max(
        config.min_color_evidence_weight,
        static_cast<double>(obs.confidence)
    );
    const perception::ColorEstimate color_est = perception::accumulate_color_evidence(
        {0.0, 0.0, 0.0, 0.0},
        perception::ConeColor::Unknown,
        obs.color,
        color_weight
    );

    return ConeTrack{
        .id = id,
        .state = (config.min_hits_to_confirm <= 1)
            ? TrackState::Confirmed
            : TrackState::Tentative,
        .last_status = AssociationStatus::NewTrack,
        .position = obs.position,
        .velocity = initial_velocity,
        .state_covariance = state_cov,
        .predicted_position = obs.position,
        .prev_matched_position = std::nullopt,
        .latest_observation = obs,
        .prev_matched_observation = std::nullopt,
        .color = color_est.dominant_color,
        .color_evidence = color_est.evidence,
        .matched_detection_id = obs.detection_id,
        .last_mahalanobis = 0.0,
        .total_hits = 1,
        .consecutive_hits = 1,
        .missed_frames = 0,
        .created_frame = current_frame,
        .last_seen_frame = current_frame
    };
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
    const double dt_s = std::clamp(
        utils::siValue(dt),
        utils::siValue(this->config.min_prediction_dt),
        utils::siValue(this->config.max_prediction_dt)
    );

    // 1. Predict all active tracks forward to the current frame timestamp.
    const std::vector<ConeTrack> predicted_tracks =
        predict_all_tracks(this->active_tracks, dt_s, this->config);

    // 2. Build gated Mahalanobis and assignment cost matrices and solve global bipartite matching.
    const AssociationMatrices matrices =
        build_association_matrices(predicted_tracks, observations, this->config);
    const double max_color_penalty = std::max(
        this->config.unknown_color_penalty,
        this->config.low_confidence_color_mismatch_penalty
    );
    const double max_state_bias = std::max(
        this->config.tentative_state_cost_bias,
        this->config.lost_state_cost_bias
    );
    const double max_valid_cost =
        this->config.mahalanobis_gate + max_color_penalty + max_state_bias;
    const std::vector<AssignmentPair> candidate_matches =
        solve_hungarian(matrices.cost_matrix, max_valid_cost);

    // 3. Classify candidate matches into unambiguous matches vs. ambiguity rejections.
    std::vector<Eigen::Vector2d> obs_positions_m;
    obs_positions_m.reserve(observations.size());
    for (const mapping::LocalConeObservation& obs : observations) {
        obs_positions_m.push_back(utils::siValue(obs.position));
    }

    std::vector<uint8_t> track_priority;
    track_priority.reserve(predicted_tracks.size());
    for (const ConeTrack& track : predicted_tracks) {
        // Shield active (Confirmed/Tentative) tracks from being invalidated by coasting Lost tracks.
        track_priority.push_back(track.state == TrackState::Lost ? uint8_t{0} : uint8_t{1});
    }

    const GatedAssociationResult classification = classify_gated_associations(
        matrices.maha_matrix,
        candidate_matches,
        obs_positions_m,
        track_priority,
        GatedAssociationConfig{
            .mahalanobis_gate = this->config.mahalanobis_gate,
            .ambiguous_mahalanobis_margin = this->config.ambiguous_mahalanobis_margin,
            .min_ambiguous_col_separation_m =
                utils::siValue(this->config.min_ambiguous_observation_separation)
        }
    );

    std::vector<ObservationAssociation> obs_associations;
    obs_associations.reserve(observations.size());
    for (const mapping::LocalConeObservation& obs : observations) {
        obs_associations.push_back(ObservationAssociation{
            .observation = obs,
            .track_id = std::nullopt,
            .track_state = TrackState::Tentative,
            .track_color = obs.color,
            .status = AssociationStatus::NewTrack,
            .mahalanobis_distance = 0.0,
            .predicted_track_position = std::nullopt
        });
    }

    // 4. Update matched tracks and advance or prune unmatched tracks.
    TrackingDiagnostics diag;
    diag.frame_index = current_frame;

    std::vector<ConeTrack> surviving_tracks;
    surviving_tracks.reserve(predicted_tracks.size() + observations.size());

    for (size_t i = 0; i < predicted_tracks.size(); ++i) {
        const ConeTrack& pred_track = predicted_tracks[i];

        if (const std::optional<size_t> obs_idx = classification.row_matched_col[i]) {
            const double best_maha = matrices.maha_matrix(
                static_cast<Eigen::Index>(i),
                static_cast<Eigen::Index>(*obs_idx)
            );
            ConeTrack updated = apply_kalman_update(
                pred_track,
                observations[*obs_idx],
                best_maha,
                current_frame,
                this->config
            );

            ObservationAssociation& assoc = obs_associations[*obs_idx];
            assoc.track_id = updated.id;
            assoc.track_state = updated.state;
            assoc.track_color = updated.color;
            assoc.status = AssociationStatus::Matched;
            assoc.mahalanobis_distance = best_maha;
            assoc.predicted_track_position = pred_track.predicted_position;

            ++diag.matched_count;
            surviving_tracks.push_back(std::move(updated));
            continue;
        }

        const bool in_fov = mapping::is_within_camera_fov(
            pred_track.predicted_position,
            this->calibration,
            this->config.fov_min_x_margin,
            this->config.fov_half_angle_margin
        );
        if (!classification.row_ambiguous_maha[i].has_value() && !in_fov) {
            ++diag.out_of_fov_count;
        }

        if (std::optional<ConeTrack> coasted = advance_unmatched_track(
                pred_track,
                classification.row_ambiguous_maha[i],
                in_fov,
                this->config
            )) {
            if (coasted->last_status == AssociationStatus::Coasting) {
                ++diag.coasting_count;
            }
            surviving_tracks.push_back(std::move(*coasted));
        } else {
            ++diag.pruned_count;
        }
    }

    // 5. Populate ambiguity diagnostics or spawn new Tentative tracks for unmatched observations.
    const utils::Velocity2d initial_vel =
        estimate_initial_track_velocity(surviving_tracks, this->config);

    for (size_t j = 0; j < observations.size(); ++j) {
        if (classification.col_matched_row[j].has_value()) {
            continue;
        }
        if (const std::optional<size_t> comp_row = classification.col_ambiguous_row[j]) {
            const ConeTrack& comp_track = predicted_tracks[*comp_row];
            ObservationAssociation& assoc = obs_associations[j];
            assoc.status = AssociationStatus::AmbiguousRejected;
            assoc.track_id = comp_track.id;
            assoc.track_state = comp_track.state;
            assoc.track_color = comp_track.color;
            assoc.mahalanobis_distance = classification.col_mahalanobis[j];
            assoc.predicted_track_position = comp_track.predicted_position;
            ++diag.ambiguous_count;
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
        obs_associations[j].track_color = new_track.color;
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

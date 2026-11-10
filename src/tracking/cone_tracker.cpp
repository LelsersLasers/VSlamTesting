#include "tracking/cone_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numbers>
#include <optional>
#include <utility>
#include <vector>

#include <Eigen/LU>

#include "tracking/hungarian.hpp"

namespace tracking {

namespace {

// Updated color evidence histogram and resolved dominant ConeColor.
struct ColorEstimate {
    std::array<double, 4> evidence{0.0, 0.0, 0.0, 0.0};
    perception::ConeColor dominant_color{perception::ConeColor::Unknown};
};

// Gated Mahalanobis distance and combined assignment cost matrices for a tracking step.
struct AssociationMatrices {
    Eigen::MatrixXd maha_matrix{};
    Eigen::MatrixXd cost_matrix{};
};

// Read-only classification of matched and ambiguous tracks/observations prior to state updates.
struct AssociationClassification {
    std::vector<std::optional<size_t>> track_matched_obs{};
    std::vector<std::optional<double>> track_ambiguous_maha{};
    std::vector<bool> obs_matched{};
    std::vector<bool> obs_ambiguous{};
    std::vector<ObservationAssociation> obs_associations{};
};

// Accumulates confidence-weighted color evidence and resolves the dominant cone color.
[[nodiscard]] ColorEstimate accumulate_color_evidence(
    std::array<double, 4> evidence,
    perception::ConeColor current_color,
    perception::ConeColor obs_color,
    float confidence,
    const ConeTrackerConfig& config
) noexcept {
    const auto idx = static_cast<size_t>(std::to_underlying(obs_color));
    if (idx < evidence.size()) {
        evidence[idx] += std::max(
            config.min_color_evidence_weight,
            static_cast<double>(confidence)
        );
    }

    const auto best_it = std::ranges::max_element(evidence);
    const perception::ConeColor resolved_color = (*best_it > 0.0)
        ? static_cast<perception::ConeColor>(std::distance(evidence.begin(), best_it))
        : current_color;

    return ColorEstimate{
        .evidence = evidence,
        .dominant_color = resolved_color
    };
}

// Computes additive cost penalty for color compatibility, or std::nullopt when incompatible.
[[nodiscard]] std::optional<double> compute_color_penalty(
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
    if (track.state == TrackState::Confirmed ||
        obs.confidence >= config.confident_color_threshold) {
        return std::nullopt;
    }
    return config.low_confidence_color_mismatch_penalty;
}

// Returns true if the predicted 2D ground position lies inside the camera's forward field of view:
// $$ X_v > X_{\text{cam}} + x_{\text{margin}}, \quad |\text{wrap}(\text{atan2}(Y_v - Y_{\text{cam}}, X_v - X_{\text{cam}}) - \psi_{\text{cam}})| \le \frac{\text{HFOV}}{2} + \psi_{\text{margin}} $$
[[nodiscard]] bool is_within_camera_fov(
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
    const double angle_diff_rad =
        std::remainder(bearing_rad - yaw_rad, 2.0 * std::numbers::pi);
    const double half_fov_rad =
        0.5 * utils::siValue(calibration.hfov) + utils::siValue(config.fov_half_angle_margin);

    return std::abs(angle_diff_rad) <= half_fov_rad;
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

    // Range-dependent lateral acceleration variance models unmeasured ego yaw acceleration $\sigma_{\ddot{\psi}} r$.
    const double range_m = std::max(1.0, pos_m.norm());
    const double sigma_ax = config.longitudinal_accel_sigma_mps2;
    const double sigma_ay = std::hypot(
        config.lateral_accel_sigma_mps2,
        config.yaw_accel_sigma_rads2 * range_m
    );

    const double dt2 = dt_s * dt_s;
    const double dt3 = dt2 * dt_s;
    const double floor_m2 = config.position_process_variance_floor_m2;

    Eigen::Matrix4d q_mat = Eigen::Matrix4d::Zero();
    q_mat(0, 0) = (1.0 / 3.0) * dt3 * sigma_ax * sigma_ax + floor_m2;
    q_mat(1, 1) = (1.0 / 3.0) * dt3 * sigma_ay * sigma_ay + floor_m2;
    q_mat(0, 2) = 0.5 * dt2 * sigma_ax * sigma_ax;
    q_mat(2, 0) = q_mat(0, 2);
    q_mat(1, 3) = 0.5 * dt2 * sigma_ay * sigma_ay;
    q_mat(3, 1) = q_mat(1, 3);
    q_mat(2, 2) = dt_s * sigma_ax * sigma_ax;
    q_mat(3, 3) = dt_s * sigma_ay * sigma_ay;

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

// Computes the Mahalanobis distance between a predicted track and a 2D ground observation:
// $$ \mathbf{r}_{ij} = \mathbf{z}_j - \hat{\mathbf{p}}_i, \quad S_{ij} = \hat{\Sigma}_i + R_j, \quad d_M(i, j) = \sqrt{\mathbf{r}_{ij}^\top S_{ij}^{-1} \mathbf{r}_{ij}} $$
[[nodiscard]] std::optional<double> compute_mahalanobis_distance(
    const ConeTrack& track,
    const mapping::LocalConeObservation& obs
) noexcept {
    const Eigen::Vector2d residual_m =
        utils::siValue(obs.position) - utils::siValue(track.predicted_position);
    const Eigen::Matrix2d s_cov =
        utils::siValue(track.position_covariance()) + utils::siValue(obs.covariance);
    const double det = s_cov(0, 0) * s_cov(1, 1) - s_cov(0, 1) * s_cov(1, 0);
    if (det <= 1.0e-12) {
        return std::nullopt;
    }

    Eigen::Matrix2d s_inv;
    s_inv(0, 0) =  s_cov(1, 1) / det;
    s_inv(1, 1) =  s_cov(0, 0) / det;
    s_inv(0, 1) = -s_cov(0, 1) / det;
    s_inv(1, 0) = -s_cov(1, 0) / det;

    const double d2 = residual_m.transpose() * s_inv * residual_m;
    return std::sqrt(std::max(0.0, d2));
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

            const double euclid_m = (
                utils::siValue(obs.position) - utils::siValue(track.predicted_position)
            ).norm();
            if (euclid_m > max_euclid_m) {
                continue;
            }

            const std::optional<double> d_maha = compute_mahalanobis_distance(track, obs);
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

// Returns indices of distinct observations (other than o_idx) that compete within the ambiguity margin for track t_idx.
[[nodiscard]] std::vector<size_t> find_competing_observations(
    size_t t_idx,
    size_t o_idx,
    double best_maha,
    const std::vector<mapping::LocalConeObservation>& observations,
    const Eigen::MatrixXd& maha_matrix,
    const std::vector<double>& obs_assigned_maha,
    const ConeTrackerConfig& config
) {
    std::vector<size_t> competitors;
    const double max_competing_maha =
        std::min(config.mahalanobis_gate, best_maha + config.ambiguous_mahalanobis_margin);
    const double min_sep_m = utils::siValue(config.min_ambiguous_observation_separation);
    const Eigen::Vector2d assigned_pos_m = utils::siValue(observations[o_idx].position);

    for (size_t j = 0; j < observations.size(); ++j) {
        if (j == o_idx) {
            continue;
        }
        const double alt_maha =
            maha_matrix(static_cast<Eigen::Index>(t_idx), static_cast<Eigen::Index>(j));
        // Ignore an observation that is already unambiguously matched to another track with much lower distance.
        if (obs_assigned_maha[j] + config.ambiguous_mahalanobis_margin < alt_maha) {
            continue;
        }
        if (alt_maha <= max_competing_maha) {
            const double sep_m =
                (utils::siValue(observations[j].position) - assigned_pos_m).norm();
            if (sep_m > min_sep_m) {
                competitors.push_back(j);
            }
        }
    }
    return competitors;
}

// Returns indices of active tracks (other than t_idx) that compete within the ambiguity margin for observation o_idx.
[[nodiscard]] std::vector<size_t> find_competing_tracks(
    size_t t_idx,
    size_t o_idx,
    double best_maha,
    const std::vector<ConeTrack>& predicted_tracks,
    const Eigen::MatrixXd& maha_matrix,
    const std::vector<double>& track_assigned_maha,
    const ConeTrackerConfig& config
) {
    std::vector<size_t> competitors;
    const double max_competing_maha =
        std::min(config.mahalanobis_gate, best_maha + config.ambiguous_mahalanobis_margin);

    for (size_t i = 0; i < predicted_tracks.size(); ++i) {
        if (i == t_idx) {
            continue;
        }
        // Do not let a Lost track invalidate a Confirmed track match.
        if (predicted_tracks[t_idx].state == TrackState::Confirmed &&
            predicted_tracks[i].state == TrackState::Lost) {
            continue;
        }
        const double alt_maha =
            maha_matrix(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(o_idx));
        // Ignore a track that is already unambiguously matched to another observation with much lower distance.
        if (track_assigned_maha[i] + config.ambiguous_mahalanobis_margin < alt_maha) {
            continue;
        }
        if (alt_maha <= max_competing_maha) {
            competitors.push_back(i);
        }
    }
    return competitors;
}

// Classifies Hungarian assignments into unambiguous matches and ambiguity rejections without mutating tracks.
[[nodiscard]] AssociationClassification classify_associations(
    const std::vector<ConeTrack>& predicted_tracks,
    const std::vector<mapping::LocalConeObservation>& observations,
    const Eigen::MatrixXd& maha_matrix,
    const std::vector<AssignmentPair>& candidate_matches,
    const ConeTrackerConfig& config
) {
    const size_t num_tracks = predicted_tracks.size();
    const size_t num_obs = observations.size();

    AssociationClassification result{
        .track_matched_obs = std::vector<std::optional<size_t>>(num_tracks, std::nullopt),
        .track_ambiguous_maha = std::vector<std::optional<double>>(num_tracks, std::nullopt),
        .obs_matched = std::vector<bool>(num_obs, false),
        .obs_ambiguous = std::vector<bool>(num_obs, false),
        .obs_associations = std::vector<ObservationAssociation>(num_obs)
    };

    for (size_t j = 0; j < num_obs; ++j) {
        result.obs_associations[j] = ObservationAssociation{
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

    struct EvaluatedPair {
        AssignmentPair pair;
        double best_maha{0.0};
        std::vector<size_t> competing_obs{};
        std::vector<size_t> competing_tracks{};
        bool is_ambiguous{false};
    };

    constexpr double inf = std::numeric_limits<double>::infinity();
    std::vector<double> track_assigned_maha(num_tracks, inf);
    std::vector<double> obs_assigned_maha(num_obs, inf);
    for (const AssignmentPair& pair : candidate_matches) {
        const double maha = maha_matrix(
            static_cast<Eigen::Index>(pair.row),
            static_cast<Eigen::Index>(pair.col)
        );
        track_assigned_maha[pair.row] = maha;
        obs_assigned_maha[pair.col] = maha;
    }

    std::vector<EvaluatedPair> evaluated;
    evaluated.reserve(candidate_matches.size());

    // Pass 1 (pure read-only): evaluate each candidate match for competing observations or tracks.
    for (const AssignmentPair& pair : candidate_matches) {
        const double best_maha = track_assigned_maha[pair.row];
        std::vector<size_t> comp_obs = find_competing_observations(
            pair.row,
            pair.col,
            best_maha,
            observations,
            maha_matrix,
            obs_assigned_maha,
            config
        );
        std::vector<size_t> comp_tracks = find_competing_tracks(
            pair.row,
            pair.col,
            best_maha,
            predicted_tracks,
            maha_matrix,
            track_assigned_maha,
            config
        );
        const bool is_ambiguous = !comp_obs.empty() || !comp_tracks.empty();

        evaluated.push_back(EvaluatedPair{
            .pair = pair,
            .best_maha = best_maha,
            .competing_obs = std::move(comp_obs),
            .competing_tracks = std::move(comp_tracks),
            .is_ambiguous = is_ambiguous
        });
    }

    // Pass 2: commit all unambiguous matches first so they cannot be clobbered by another pair's ambiguity list.
    for (const EvaluatedPair& ev : evaluated) {
        if (ev.is_ambiguous) {
            continue;
        }
        result.track_matched_obs[ev.pair.row] = ev.pair.col;
        result.obs_matched[ev.pair.col] = true;
    }

    // Pass 3: record ambiguity diagnostics for rejected pairs and their unmatched competitors.
    for (const EvaluatedPair& ev : evaluated) {
        if (!ev.is_ambiguous) {
            continue;
        }
        const size_t t_idx = ev.pair.row;
        const size_t o_idx = ev.pair.col;
        const ConeTrack& track = predicted_tracks[t_idx];

        result.track_ambiguous_maha[t_idx] = ev.best_maha;
        for (size_t alt_t : ev.competing_tracks) {
            if (!result.track_matched_obs[alt_t].has_value() &&
                !result.track_ambiguous_maha[alt_t].has_value()) {
                result.track_ambiguous_maha[alt_t] = maha_matrix(
                    static_cast<Eigen::Index>(alt_t),
                    static_cast<Eigen::Index>(o_idx)
                );
            }
        }

        auto mark_obs_ambiguous = [&](size_t obs_idx, double maha_dist) {
            if (result.obs_matched[obs_idx]) {
                return;
            }
            result.obs_ambiguous[obs_idx] = true;
            ObservationAssociation& assoc = result.obs_associations[obs_idx];
            assoc.status = AssociationStatus::AmbiguousRejected;
            assoc.mahalanobis_distance = maha_dist;
            assoc.track_id = track.id;
            assoc.track_state = track.state;
            assoc.predicted_track_position = track.predicted_position;
        };

        mark_obs_ambiguous(o_idx, ev.best_maha);
        for (size_t alt_o : ev.competing_obs) {
            const double alt_maha = maha_matrix(
                static_cast<Eigen::Index>(t_idx),
                static_cast<Eigen::Index>(alt_o)
            );
            mark_obs_ambiguous(alt_o, alt_maha);
        }
    }

    // Pass 4: flag any remaining unmatched observation that still fell inside an existing track's gate
    // so it does not spawn a duplicate track on top of an active track.
    for (size_t j = 0; j < num_obs; ++j) {
        if (result.obs_matched[j] || result.obs_ambiguous[j]) {
            continue;
        }
        for (size_t i = 0; i < num_tracks; ++i) {
            const double d_maha =
                maha_matrix(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
            if (d_maha <= config.mahalanobis_gate) {
                result.obs_ambiguous[j] = true;
                ObservationAssociation& assoc = result.obs_associations[j];
                assoc.status = AssociationStatus::AmbiguousRejected;
                assoc.track_id = predicted_tracks[i].id;
                assoc.track_state = predicted_tracks[i].state;
                assoc.mahalanobis_distance = d_maha;
                assoc.predicted_track_position = predicted_tracks[i].predicted_position;
                break;
            }
        }
    }

    return result;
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
    const Eigen::Matrix2d r_cov = utils::siValue(obs.covariance);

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
        predicted_track.state_covariance.leftCols<2>() * s_cov.inverse();

    const Eigen::Vector4d x_upd = x_pred + kalman_gain * innovation;
    const Eigen::Matrix4d i_kh = Eigen::Matrix4d::Identity() - kalman_gain * h_mat;
    updated.state_covariance = (
        i_kh * predicted_track.state_covariance * i_kh.transpose() +
        kalman_gain * r_cov * kalman_gain.transpose()
    ).eval();

    updated.position = utils::pos2d(x_upd(0), x_upd(1));
    updated.velocity = utils::vel2d(x_upd(2), x_upd(3));
    updated.latest_observation = obs;

    const ColorEstimate color_est = accumulate_color_evidence(
        predicted_track.color_evidence,
        predicted_track.color,
        obs.color,
        obs.confidence,
        config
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
        if (track.state == TrackState::Confirmed && track.total_hits >= 2) {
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

    const ColorEstimate color_est = accumulate_color_evidence(
        {0.0, 0.0, 0.0, 0.0},
        perception::ConeColor::Unknown,
        obs.color,
        obs.confidence,
        config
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
    const double max_valid_cost =
        this->config.mahalanobis_gate +
        this->config.low_confidence_color_mismatch_penalty +
        this->config.lost_state_cost_bias;
    const std::vector<AssignmentPair> candidate_matches =
        solve_hungarian(matrices.cost_matrix, max_valid_cost);

    // 3. Classify candidate matches into unambiguous matches vs. ambiguity rejections.
    AssociationClassification classification = classify_associations(
        predicted_tracks,
        observations,
        matrices.maha_matrix,
        candidate_matches,
        this->config
    );

    // 4. Update matched tracks and advance or prune unmatched tracks.
    TrackingDiagnostics diag;
    diag.frame_index = current_frame;

    std::vector<ConeTrack> surviving_tracks;
    surviving_tracks.reserve(predicted_tracks.size() + observations.size());

    for (size_t i = 0; i < predicted_tracks.size(); ++i) {
        const ConeTrack& pred_track = predicted_tracks[i];

        if (const std::optional<size_t> obs_idx = classification.track_matched_obs[i]) {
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

            ObservationAssociation& assoc = classification.obs_associations[*obs_idx];
            assoc.track_id = updated.id;
            assoc.track_state = updated.state;
            assoc.status = AssociationStatus::Matched;
            assoc.mahalanobis_distance = best_maha;
            assoc.predicted_track_position = pred_track.predicted_position;
            assoc.color = updated.color;

            ++diag.matched_count;
            surviving_tracks.push_back(std::move(updated));
            continue;
        }

        const bool in_fov = is_within_camera_fov(
            pred_track.predicted_position,
            this->calibration,
            this->config
        );
        if (!classification.track_ambiguous_maha[i].has_value() && !in_fov) {
            ++diag.out_of_fov_count;
        }

        if (std::optional<ConeTrack> coasted = advance_unmatched_track(
                pred_track,
                classification.track_ambiguous_maha[i],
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

    // 5. Spawn new Tentative tracks for unassociated, non-ambiguous observations.
    const utils::Velocity2d initial_vel =
        estimate_initial_track_velocity(surviving_tracks, this->config);

    for (size_t j = 0; j < observations.size(); ++j) {
        if (classification.obs_matched[j]) {
            continue;
        }
        if (classification.obs_ambiguous[j]) {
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
        classification.obs_associations[j].track_id = new_id;
        classification.obs_associations[j].track_state = new_track.state;
        classification.obs_associations[j].status = AssociationStatus::NewTrack;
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
        .observation_associations = std::move(classification.obs_associations),
        .diagnostics = diag
    };
}

} // namespace tracking

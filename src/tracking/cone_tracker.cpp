#include "tracking/cone_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "geometry/covariance.hpp"
#include "tracking/gated_association.hpp"
#include "tracking/hungarian.hpp"

namespace tracking {

namespace {

// Gated Mahalanobis distance and combined assignment cost matrices for a tracking step.
struct AssociationMatrices {
    Eigen::MatrixXd maha_matrix{};
    Eigen::MatrixXd cost_matrix{};
};

// Combined Hungarian assignment and 4-pass ambiguity classification output.
struct ObservationAssociationStage {
    AssociationMatrices matrices{};
    GatedAssociationResult classification{};
};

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
    const std::vector<camera::LocalConeObservation>& observations,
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
            const camera::LocalConeObservation& obs = observations[j];

            const std::optional<double> color_penalty = utils::compute_color_match_penalty(
                track.color,
                track.state == TrackState::Confirmed,
                obs.color,
                obs.confidence,
                config.color_match
            );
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
            if (!d_maha.has_value() || *d_maha > config.association.mahalanobis_gate) {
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

// Runs gated Hungarian assignment and 4-pass ambiguity classification between predicted tracks and observations.
[[nodiscard]] ObservationAssociationStage associate_observations(
    const std::vector<ConeTrack>& predicted_tracks,
    const std::vector<camera::LocalConeObservation>& observations,
    const ConeTrackerConfig& config
) {
    AssociationMatrices matrices =
        build_association_matrices(predicted_tracks, observations, config);

    const double max_color_penalty = std::max({
        config.color_match.unknown_color_penalty,
        config.color_match.orange_variant_penalty,
        config.color_match.low_confidence_color_mismatch_penalty
    });
    const double max_state_bias = std::max(
        config.tentative_state_cost_bias,
        config.lost_state_cost_bias
    );
    const double max_valid_cost =
        config.association.mahalanobis_gate + max_color_penalty + max_state_bias;
    const std::vector<AssignmentPair> candidate_matches =
        solve_hungarian(matrices.cost_matrix, max_valid_cost);

    std::vector<Eigen::Vector2d> obs_positions_m;
    obs_positions_m.reserve(observations.size());
    for (const camera::LocalConeObservation& obs : observations) {
        obs_positions_m.push_back(utils::siValue(obs.position));
    }

    std::vector<uint8_t> track_priority;
    track_priority.reserve(predicted_tracks.size());
    for (const ConeTrack& track : predicted_tracks) {
        // Shield active (Confirmed/Tentative) tracks from being invalidated by coasting Lost tracks.
        track_priority.push_back(track.state == TrackState::Lost ? uint8_t{0} : uint8_t{1});
    }

    GatedAssociationResult classification = classify_gated_associations(
        matrices.maha_matrix,
        candidate_matches,
        obs_positions_m,
        track_priority,
        config.association
    );

    return ObservationAssociationStage{
        .matrices = std::move(matrices),
        .classification = std::move(classification)
    };
}

// Applies the Joseph-form Kalman measurement update and returns the updated ConeTrack:
// $$ K = P_{k|k-1} H^\top S^{-1}, \quad \mathbf{x}_k = \hat{\mathbf{x}}_{k|k-1} + K \mathbf{r}, \quad P_k = (I - K H) P_{k|k-1} (I - K H)^\top + K R K^\top $$
[[nodiscard]] ConeTrack apply_kalman_update(
    const ConeTrack& predicted_track,
    const camera::LocalConeObservation& obs,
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
        config.color_match.min_color_evidence_weight,
        static_cast<double>(obs.confidence)
    );
    const utils::ColorEstimate color_est = utils::accumulate_color_evidence(
        predicted_track.color_evidence,
        predicted_track.color,
        obs.color,
        color_weight
    );
    updated.color_evidence = color_est.evidence;
    updated.color = color_est.dominant_color;

    updated.matched_detection_id = obs.detection_id;
    updated.last_status = AssociationStatus::Matched;

    ++updated.total_hits;
    ++updated.consecutive_hits;
    updated.missed_frames = 0;

    if (updated.state == TrackState::Lost ||
        updated.consecutive_hits >= config.min_hits_to_confirm) {
        updated.state = TrackState::Confirmed;
    }

    return updated;
}

// Advances an unmatched track's lifecycle state, returning std::nullopt when the track should be pruned.
[[nodiscard]] std::optional<ConeTrack> advance_unmatched_track(
    const ConeTrack& predicted_track,
    bool was_ambiguous,
    bool in_fov,
    const ConeTrackerConfig& config
) noexcept {
    ConeTrack next = predicted_track;
    ++next.missed_frames;
    next.consecutive_hits = 0;

    if (was_ambiguous) {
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
    const camera::LocalConeObservation& obs,
    const utils::Velocity2d& initial_velocity,
    const ConeTrackerConfig& config
) noexcept {
    const double vel_sigma = utils::siValue(config.initial_velocity_sigma);
    const double vel_var = vel_sigma * vel_sigma;

    Eigen::Matrix4d state_cov = Eigen::Matrix4d::Zero();
    state_cov.topLeftCorner<2, 2>() = utils::siValue(obs.covariance);
    state_cov(2, 2) = vel_var;
    state_cov(3, 3) = vel_var;

    const double color_weight = std::max(
        config.color_match.min_color_evidence_weight,
        static_cast<double>(obs.confidence)
    );
    const utils::ColorEstimate color_est = utils::accumulate_color_evidence(
        {0.0, 0.0, 0.0, 0.0},
        utils::ConeColor::Unknown,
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
        .total_hits = 1,
        .consecutive_hits = 1,
        .missed_frames = 0
    };
}

// Initializes default per-observation association records prior to track matching.
[[nodiscard]] std::vector<ObservationAssociation> init_observation_associations(
    const std::vector<camera::LocalConeObservation>& observations
) {
    std::vector<ObservationAssociation> obs_associations;
    obs_associations.reserve(observations.size());
    for (const camera::LocalConeObservation& obs : observations) {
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
    return obs_associations;
}

// Updates matched tracks with Kalman measurements and advances or prunes unmatched tracks.
[[nodiscard]] std::vector<ConeTrack> update_and_prune_tracks(
    const std::vector<ConeTrack>& predicted_tracks,
    const std::vector<camera::LocalConeObservation>& observations,
    const ObservationAssociationStage& assoc_stage,
    const camera::CameraCalibration& calibration,
    const ConeTrackerConfig& config,
    std::vector<ObservationAssociation>& obs_associations,
    TrackingDiagnostics& diag
) {
    std::vector<ConeTrack> surviving_tracks;
    surviving_tracks.reserve(predicted_tracks.size() + observations.size());

    for (size_t i = 0; i < predicted_tracks.size(); ++i) {
        const ConeTrack& pred_track = predicted_tracks[i];

        if (const std::optional<size_t> obs_idx = assoc_stage.classification.row_matched_col[i]) {
            const double best_maha = assoc_stage.matrices.maha_matrix(
                static_cast<Eigen::Index>(i),
                static_cast<Eigen::Index>(*obs_idx)
            );
            ConeTrack updated = apply_kalman_update(
                pred_track,
                observations[*obs_idx],
                config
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

        const bool in_fov = camera::is_within_camera_fov(
            pred_track.predicted_position,
            calibration,
            config.fov_min_x_margin,
            config.fov_half_angle_margin
        );
        const bool was_ambiguous = assoc_stage.classification.row_ambiguous_maha[i].has_value();
        if (!was_ambiguous && !in_fov) {
            ++diag.out_of_fov_count;
        }

        if (std::optional<ConeTrack> coasted =
                advance_unmatched_track(pred_track, was_ambiguous, in_fov, config)) {
            if (coasted->last_status == AssociationStatus::Coasting) {
                ++diag.coasting_count;
            }
            surviving_tracks.push_back(std::move(*coasted));
        } else {
            ++diag.pruned_count;
        }
    }

    return surviving_tracks;
}

// Records ambiguity diagnostics or spawns new Tentative tracks for unmatched observations.
void spawn_unmatched_tracks(
    const std::vector<ConeTrack>& predicted_tracks,
    const std::vector<camera::LocalConeObservation>& observations,
    const GatedAssociationResult& classification,
    const ConeTrackerConfig& config,
    uint64_t& next_track_id,
    std::vector<ConeTrack>& surviving_tracks,
    std::vector<ObservationAssociation>& obs_associations,
    TrackingDiagnostics& diag
) {
    const utils::Velocity2d initial_vel =
        estimate_initial_track_velocity(surviving_tracks, config);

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

        const utils::TrackId new_id{next_track_id++};
        ConeTrack new_track = create_tentative_track(
            new_id,
            observations[j],
            initial_vel,
            config
        );
        obs_associations[j].track_id = new_id;
        obs_associations[j].track_state = new_track.state;
        obs_associations[j].track_color = new_track.color;
        obs_associations[j].status = AssociationStatus::NewTrack;
        surviving_tracks.push_back(std::move(new_track));
        ++diag.new_tracks_count;
    }
}

void tally_track_states(
    const std::vector<ConeTrack>& tracks,
    TrackingDiagnostics& diag
) noexcept {
    for (const ConeTrack& track : tracks) {
        if (track.state == TrackState::Confirmed) {
            ++diag.confirmed_tracks;
        } else if (track.state == TrackState::Tentative) {
            ++diag.tentative_tracks;
        } else {
            ++diag.lost_tracks;
        }
    }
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
    const camera::CameraCalibration& calibration,
    const ConeTrackerConfig& config
)
    : calibration(calibration),
      config(config) {}

void ConeTracker::reset() noexcept {
    this->active_tracks.clear();
}

const std::vector<ConeTrack>& ConeTracker::tracks() const noexcept {
    return this->active_tracks;
}

TrackingResult ConeTracker::update(
    const std::vector<camera::LocalConeObservation>& observations,
    utils::FrameIndex frame_index,
    utils::Duration dt
) {
    const double dt_s = std::clamp(
        utils::siValue(dt),
        utils::siValue(this->config.min_prediction_dt),
        utils::siValue(this->config.max_prediction_dt)
    );

    const std::vector<ConeTrack> predicted_tracks =
        predict_all_tracks(this->active_tracks, dt_s, this->config);
    const ObservationAssociationStage assoc_stage =
        associate_observations(predicted_tracks, observations, this->config);

    std::vector<ObservationAssociation> obs_associations =
        init_observation_associations(observations);
    TrackingDiagnostics diag;
    diag.frame_index = frame_index;

    std::vector<ConeTrack> surviving_tracks = update_and_prune_tracks(
        predicted_tracks,
        observations,
        assoc_stage,
        this->calibration,
        this->config,
        obs_associations,
        diag
    );
    spawn_unmatched_tracks(
        predicted_tracks,
        observations,
        assoc_stage.classification,
        this->config,
        this->next_track_id,
        surviving_tracks,
        obs_associations,
        diag
    );

    this->active_tracks = std::move(surviving_tracks);
    tally_track_states(this->active_tracks, diag);

    return TrackingResult{
        .tracks = this->active_tracks,
        .observation_associations = std::move(obs_associations),
        .diagnostics = diag
    };
}

} // namespace tracking

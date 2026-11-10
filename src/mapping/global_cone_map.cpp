#include "mapping/global_cone_map.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <Eigen/Eigenvalues>

#include "tracking/hungarian.hpp"

namespace mapping {

namespace {

// Active current-frame cone observation paired with its world-frame projection.
struct ProjectedFrameObservation {
    utils::TrackId track_id{};
    tracking::TrackState track_state{tracking::TrackState::Tentative};
    uint32_t track_hits{1};
    LandmarkObservationRecord record{};
};

// Gated Mahalanobis distance and total assignment cost matrices between active landmarks and frame observations.
struct LandmarkAssociationMatrices {
    std::vector<size_t> active_landmark_indices{};
    Eigen::MatrixXd maha_matrix{};
    Eigen::MatrixXd cost_matrix{};
};

// Wraps the shared eigenbasis covariance conditioning helper with GlobalMapConfig parameters.
[[nodiscard]] Eigen::Matrix2d condition_world_observation_covariance(
    const Eigen::Matrix2d& raw_cov,
    const GlobalMapConfig& config
) noexcept {
    return condition_cone_covariance_2d(
        raw_cov,
        config.min_landmark_positional_sigma,
        config.cross_ray_variance_fraction
    );
}

// Computes the conditioned world-frame observation information matrix $\Lambda_{\text{meas}} = \Sigma_{\text{cond},w}^{-1}$.
[[nodiscard]] Eigen::Matrix2d compute_observation_information(
    const Eigen::Matrix2d& raw_cov,
    const GlobalMapConfig& config
) noexcept {
    return geometry::invert_2x2_spd(
        condition_world_observation_covariance(raw_cov, config)
    );
}

// Caps the eigenvalues of a 2x2 information matrix $\Lambda$ at $1 / \sigma_{\min}^2$ when computing
// marginal covariance so repeated measurements with shared calibration errors cannot collapse uncertainty to zero.
[[nodiscard]] Eigen::Matrix2d clamp_information_matrix(
    const Eigen::Matrix2d& info_mat,
    const GlobalMapConfig& config
) noexcept {
    const double min_sigma_m = std::max(
        1.0e-3,
        utils::siValue(config.min_landmark_positional_sigma)
    );
    const double max_info = 1.0 / (min_sigma_m * min_sigma_m);
    constexpr double min_info = 1.0e-4;

    const Eigen::Matrix2d sym = 0.5 * (info_mat + info_mat.transpose());
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> solver(sym);
    if (solver.info() != Eigen::Success) {
        return sym;
    }

    Eigen::Vector2d evals = solver.eigenvalues();
    evals(0) = std::clamp(evals(0), min_info, max_info);
    evals(1) = std::clamp(evals(1), min_info, max_info);
    const Eigen::Matrix2d& evecs = solver.eigenvectors();
    return (evecs * evals.asDiagonal() * evecs.transpose()).eval();
}

// Bounds the translational and yaw variances of a $3 \times 3$ pose covariance matrix,
// dropping translation-yaw cross-terms so lever-arm anti-correlation does not artificially
// shrink propagated world-frame landmark observation uncertainty.
[[nodiscard]] Eigen::Matrix3d bound_pose_covariance(
    const Eigen::Matrix3d& raw_cov,
    const GlobalMapConfig& config
) noexcept {
    const double max_trans_var =
        utils::siValue(config.max_local_pose_trans_sigma) *
        utils::siValue(config.max_local_pose_trans_sigma);
    const double max_yaw_var =
        utils::siValue(config.max_local_pose_yaw_sigma) *
        utils::siValue(config.max_local_pose_yaw_sigma);

    Eigen::Matrix3d bounded = Eigen::Matrix3d::Zero();
    bounded(0, 0) = std::clamp(raw_cov(0, 0), 0.0, max_trans_var);
    bounded(1, 1) = std::clamp(raw_cov(1, 1), 0.0, max_trans_var);
    bounded(2, 2) = std::clamp(raw_cov(2, 2), 0.0, max_yaw_var);

    const double max_xy = std::sqrt(bounded(0, 0) * bounded(1, 1));
    const double sym_xy = 0.5 * (raw_cov(0, 1) + raw_cov(1, 0));
    bounded(0, 1) = std::clamp(sym_xy, -max_xy, max_xy);
    bounded(1, 0) = bounded(0, 1);
    return bounded;
}

// Extracts a bounded world-frame $3 \times 3$ pose covariance for measurement projection.
// Vehicle-frame relative step covariances are bounded in the vehicle frame first and then rotated
// into the world frame via $J_{\text{rot}} \Sigma_{\text{local}} J_{\text{rot}}^\top$, while a world-frame
// fallback covariance is bounded directly without double-rotating.
[[nodiscard]] Eigen::Matrix3d extract_bounded_world_pose_covariance(
    const odometry::OdometryResult& odometry,
    const GlobalMapConfig& config
) noexcept {
    if (odometry.latest_registration.is_accepted()) {
        const Eigen::Matrix3d bounded_local =
            bound_pose_covariance(odometry.latest_registration.covariance, config);
        return geometry::rotate_pose_covariance_to_world(
            odometry.current_pose,
            bounded_local
        );
    }
    if (odometry.latest_node.has_value() &&
        !odometry.latest_node->relative_covariance.isZero(1.0e-12)) {
        const Eigen::Matrix3d bounded_local =
            bound_pose_covariance(odometry.latest_node->relative_covariance, config);
        return geometry::rotate_pose_covariance_to_world(
            odometry.current_pose,
            bounded_local
        );
    }
    return bound_pose_covariance(odometry.current_pose_covariance, config);
}

// Computes additive cost penalty for color compatibility between a landmark and observation,
// or std::nullopt when colors conflict with high confidence.
[[nodiscard]] std::optional<double> compute_landmark_color_penalty(
    const GlobalLandmark& landmark,
    const LocalConeObservation& obs,
    const GlobalMapConfig& config
) noexcept {
    return perception::compute_color_match_penalty(
        landmark.color,
        landmark.status == LandmarkStatus::Confirmed,
        obs.color,
        obs.confidence,
        perception::ColorMatchConfig{
            .unknown_color_penalty = config.unknown_color_penalty,
            .orange_variant_penalty = config.orange_variant_penalty,
            .low_confidence_color_mismatch_penalty = config.low_confidence_color_mismatch_penalty,
            .confident_color_threshold = config.confident_color_threshold,
            .min_color_evidence_weight = config.min_color_evidence_weight
        }
    );
}

// Computes world-frame Mahalanobis distance between a persistent landmark and a projected observation:
// $$ S_{ij} = \Sigma_{\mathbf{m},i} + \Sigma_{\text{meas},w,j} + \sigma_{\text{drift}}^2 \Delta k\, I_2, \quad d_M = \sqrt{\mathbf{r}_w^\top S_{ij}^{-1} \mathbf{r}_w} $$
[[nodiscard]] std::optional<double> compute_world_mahalanobis_distance(
    const GlobalLandmark& landmark,
    const LandmarkObservationRecord& obs_rec,
    uint64_t current_frame,
    const GlobalMapConfig& config
) noexcept {
    const Eigen::Vector2d residual_m =
        utils::siValue(obs_rec.world_position) - utils::siValue(landmark.position);

    const uint64_t missed_gap = (current_frame > landmark.last_observed_frame + 1)
        ? std::min<uint64_t>(
              config.max_drift_missed_frames,
              current_frame - landmark.last_observed_frame - 1
          )
        : 0;
    const double drift_sigma_m = utils::siValue(config.drift_sigma_per_missed_frame);
    const double drift_var_m2 =
        static_cast<double>(missed_gap) * drift_sigma_m * drift_sigma_m;

    const Eigen::Matrix2d obs_cov = condition_world_observation_covariance(
        utils::siValue(obs_rec.world_observation_covariance),
        config
    );
    Eigen::Matrix2d s_cov =
        utils::siValue(landmark.marginal_covariance) + obs_cov;
    s_cov.diagonal().array() += drift_var_m2;

    return geometry::mahalanobis_distance_2d(residual_m, s_cov);
}

// Builds the gated Mahalanobis and assignment cost matrices between active landmarks and current observations.
[[nodiscard]] LandmarkAssociationMatrices build_landmark_association_matrices(
    const std::vector<GlobalLandmark>& landmarks,
    const std::vector<ProjectedFrameObservation>& frame_obs,
    uint64_t current_frame,
    const GlobalMapConfig& config
) {
    std::vector<size_t> active_indices;
    active_indices.reserve(landmarks.size());
    for (size_t i = 0; i < landmarks.size(); ++i) {
        if (landmarks[i].is_active()) {
            active_indices.push_back(i);
        }
    }

    std::unordered_set<utils::TrackId> current_frame_tracks;
    current_frame_tracks.reserve(frame_obs.size());
    for (const ProjectedFrameObservation& f_obs : frame_obs) {
        if (f_obs.track_id.is_valid()) {
            current_frame_tracks.insert(f_obs.track_id);
        }
    }

    constexpr double inf = std::numeric_limits<double>::infinity();
    const auto num_rows = static_cast<Eigen::Index>(active_indices.size());
    const auto num_cols = static_cast<Eigen::Index>(frame_obs.size());

    LandmarkAssociationMatrices mats{
        .active_landmark_indices = std::move(active_indices),
        .maha_matrix = Eigen::MatrixXd::Constant(num_rows, num_cols, inf),
        .cost_matrix = Eigen::MatrixXd::Constant(num_rows, num_cols, inf)
    };

    const double max_euclid_m = utils::siValue(config.max_association_distance);
    const double max_cont_euclid_m =
        utils::siValue(config.max_continuity_association_distance);
    for (size_t r = 0; r < mats.active_landmark_indices.size(); ++r) {
        const GlobalLandmark& lm = landmarks[mats.active_landmark_indices[r]];
        const double status_bias = (lm.status == LandmarkStatus::Confirmed)
            ? 0.0
            : config.tentative_landmark_cost_bias;

        const bool locked_to_active_track =
            lm.latest_track_id.has_value() &&
            current_frame_tracks.contains(*lm.latest_track_id) &&
            (current_frame <= lm.last_observed_frame + config.recent_track_lock_frames);

        for (size_t c = 0; c < frame_obs.size(); ++c) {
            const ProjectedFrameObservation& obs = frame_obs[c];

            // Anti-merge guard: if this landmark was just observed by a different track that is
            // simultaneously visible in the current frame, block hijacking by a second track.
            if (locked_to_active_track && obs.track_id != *lm.latest_track_id) {
                continue;
            }

            const bool is_same_recent_track =
                lm.latest_track_id.has_value() &&
                *lm.latest_track_id == obs.track_id &&
                (current_frame <= lm.last_observed_frame + config.recent_track_lock_frames);
            const double allowed_euclid_m = is_same_recent_track
                ? max_cont_euclid_m
                : max_euclid_m;
            const double allowed_maha = is_same_recent_track
                ? config.continuity_mahalanobis_gate
                : config.mahalanobis_gate;

            const std::optional<double> color_penalty = is_same_recent_track
                ? std::optional<double>(0.0)
                : compute_landmark_color_penalty(lm, obs.record.local_observation, config);
            if (!color_penalty.has_value()) {
                continue;
            }

            const double euclid_m =
                utils::siValue(utils::distance(lm.position, obs.record.world_position));
            if (euclid_m > allowed_euclid_m) {
                continue;
            }

            const std::optional<double> d_maha = compute_world_mahalanobis_distance(
                lm,
                obs.record,
                current_frame,
                config
            );
            if (!d_maha.has_value() || *d_maha > allowed_maha) {
                continue;
            }

            const double continuity_bonus = is_same_recent_track
                ? config.track_continuity_cost_bonus
                : 0.0;

            const auto r_idx = static_cast<Eigen::Index>(r);
            const auto c_idx = static_cast<Eigen::Index>(c);
            mats.maha_matrix(r_idx, c_idx) = *d_maha;
            mats.cost_matrix(r_idx, c_idx) = std::max(
                0.0,
                *d_maha + *color_penalty + status_bias - continuity_bonus
            );
        }
    }

    return mats;
}

// Classifies Hungarian assignments between active landmarks and frame observations using the shared
// 4-pass gated classifier plus track-ownership and physical-separation duplicate guards.
[[nodiscard]] tracking::GatedAssociationResult classify_landmark_associations(
    const std::vector<GlobalLandmark>& landmarks,
    const LandmarkAssociationMatrices& mats,
    const std::vector<ProjectedFrameObservation>& frame_obs,
    const std::vector<tracking::AssignmentPair>& candidate_matches,
    const GlobalMapConfig& config
) {
    const size_t num_active = mats.active_landmark_indices.size();
    const size_t num_obs = frame_obs.size();

    std::vector<Eigen::Vector2d> obs_positions_m;
    obs_positions_m.reserve(num_obs);
    for (const ProjectedFrameObservation& obs : frame_obs) {
        obs_positions_m.push_back(utils::siValue(obs.record.world_position));
    }

    std::vector<uint8_t> landmark_priority;
    landmark_priority.reserve(num_active);
    for (size_t idx : mats.active_landmark_indices) {
        landmark_priority.push_back(
            landmarks[idx].status == LandmarkStatus::Confirmed ? uint8_t{1} : uint8_t{0}
        );
    }

    std::vector<uint8_t> candidate_exempt_mask;
    candidate_exempt_mask.reserve(candidate_matches.size());
    for (const tracking::AssignmentPair& pair : candidate_matches) {
        const GlobalLandmark& assigned_lm = landmarks[mats.active_landmark_indices[pair.row]];
        const ProjectedFrameObservation& assigned_obs = frame_obs[pair.col];
        const bool has_track_continuity =
            assigned_lm.latest_track_id.has_value() &&
            *assigned_lm.latest_track_id == assigned_obs.track_id;
        candidate_exempt_mask.push_back(has_track_continuity ? uint8_t{1} : uint8_t{0});
    }

    tracking::GatedAssociationResult result = tracking::classify_gated_associations(
        mats.maha_matrix,
        candidate_matches,
        obs_positions_m,
        landmark_priority,
        tracking::GatedAssociationConfig{
            .mahalanobis_gate = config.mahalanobis_gate,
            .ambiguous_mahalanobis_margin = config.ambiguous_mahalanobis_margin,
            .min_ambiguous_col_separation_m = utils::siValue(config.min_ambiguous_separation)
        },
        candidate_exempt_mask
    );

    // Supplement Pass 4: block any remaining unmatched observation that belongs to a TrackId already
    // owning a recent active landmark or lies within min_distinct_cone_separation of an active landmark.
    const double min_distinct_sep_m = utils::siValue(config.min_distinct_cone_separation);
    for (size_t c = 0; c < num_obs; ++c) {
        if (result.col_matched_row[c].has_value() ||
            result.col_ambiguous_row[c].has_value()) {
            continue;
        }
        for (size_t r = 0; r < num_active; ++r) {
            const GlobalLandmark& lm = landmarks[mats.active_landmark_indices[r]];
            const bool owns_same_recent_track =
                lm.latest_track_id.has_value() &&
                *lm.latest_track_id == frame_obs[c].track_id &&
                (frame_obs[c].record.frame_index <=
                 lm.last_observed_frame + config.recent_track_lock_frames);
            const double dist_to_lm_m = utils::siValue(
                utils::distance(lm.position, frame_obs[c].record.world_position)
            );
            if (owns_same_recent_track || dist_to_lm_m < min_distinct_sep_m) {
                const double d_maha = mats.maha_matrix(
                    static_cast<Eigen::Index>(r),
                    static_cast<Eigen::Index>(c)
                );
                result.col_ambiguous_row[c] = r;
                result.col_mahalanobis[c] = std::isfinite(d_maha) ? d_maha : 0.0;
                break;
            }
        }
    }

    return result;
}

// Probabilistically fuses a new world-frame observation into an existing landmark using cumulative
// canonical information form with Huber robust downweighting for high-innovation measurements:
// $$ w_{\text{eff}} = w_{\text{indep}} \cdot \min\!\left(1,\; \frac{k_{\text{Huber}}}{d_M}\right), \quad \Lambda_i^+ = \Lambda_i + w_{\text{eff}} \Lambda_{\text{meas}}, \quad \boldsymbol{\eta}_i^+ = \boldsymbol{\eta}_i + w_{\text{eff}} \Lambda_{\text{meas}}\mathbf{z}_w $$
void fuse_observation_into_landmark(
    GlobalLandmark& landmark,
    const LandmarkObservationRecord& obs_rec,
    double mahalanobis_dist,
    const GlobalMapConfig& config,
    GlobalMapDiagnostics& diag
) {
    const Eigen::Vector2d z_w = utils::siValue(obs_rec.world_position);
    Eigen::Matrix2d meas_cov_m2 =
        utils::siValue(obs_rec.world_observation_covariance);

    // Account for accumulated dead-reckoning pose drift over the frames elapsed since this
    // landmark was anchored so late close-range observations do not pull confirmed landmarks.
    const uint64_t frame_span = (obs_rec.frame_index > landmark.created_frame)
        ? std::min<uint64_t>(
              config.max_drift_missed_frames,
              obs_rec.frame_index - landmark.created_frame
          )
        : 0;
    const double drift_sigma_m = utils::siValue(config.drift_sigma_per_missed_frame);
    meas_cov_m2.diagonal().array() +=
        static_cast<double>(frame_span) * drift_sigma_m * drift_sigma_m;

    const Eigen::Matrix2d meas_info =
        compute_observation_information(meas_cov_m2, config);

    const double base_gain = std::clamp(config.repeated_observation_information_gain, 0.02, 1.0);
    const double huber_weight =
        (mahalanobis_dist > config.huber_mahalanobis_threshold && mahalanobis_dist > 1.0e-6)
            ? (config.huber_mahalanobis_threshold / mahalanobis_dist)
            : 1.0;
    const double gain = base_gain * huber_weight;

    const Eigen::Matrix2d updated_info =
        landmark.information_matrix + gain * meas_info;
    const Eigen::Vector2d updated_eta =
        landmark.information_vector + gain * (meas_info * z_w);
    const Eigen::Vector2d fused_pos_m =
        geometry::invert_2x2_spd(updated_info) * updated_eta;

    const Eigen::Matrix2d clamped_info = clamp_information_matrix(updated_info, config);
    const Eigen::Matrix2d marginal_cov_m2 = geometry::invert_2x2_spd(clamped_info);

    landmark.position = utils::pos2d(fused_pos_m);
    landmark.marginal_covariance = utils::cov2d(marginal_cov_m2);
    landmark.latest_observation_covariance = obs_rec.world_observation_covariance;
    landmark.information_matrix = updated_info;
    landmark.information_vector = updated_eta;

    const double color_weight = std::max(
        config.min_color_evidence_weight,
        static_cast<double>(obs_rec.local_observation.confidence)
    );
    const perception::ColorEstimate color_est = perception::accumulate_color_evidence(
        landmark.color_evidence,
        landmark.color,
        obs_rec.local_observation.color,
        color_weight
    );
    landmark.color_evidence = color_est.evidence;
    landmark.color = color_est.dominant_color;

    landmark.observation_history.push_back(obs_rec);
    landmark.latest_track_id = obs_rec.track_id;
    landmark.last_observed_pose_id = obs_rec.pose_id;
    landmark.last_observed_frame = obs_rec.frame_index;
    ++landmark.observation_count;
    landmark.expected_in_fov_misses = 0;

    if (landmark.status == LandmarkStatus::Tentative &&
        landmark.observation_count >= config.min_observations_to_confirm &&
        marginal_cov_m2.trace() <= config.max_confirmation_variance_m2) {
        landmark.status = LandmarkStatus::Confirmed;
        ++diag.newly_confirmed_count;
    }
}

// Initializes a new Tentative (or immediately Confirmed if min_observations_to_confirm <= 1) GlobalLandmark.
[[nodiscard]] GlobalLandmark create_initial_landmark(
    utils::LandmarkId id,
    const LandmarkObservationRecord& obs_rec,
    const GlobalMapConfig& config
) {
    const Eigen::Vector2d z_w = utils::siValue(obs_rec.world_position);
    const Eigen::Matrix2d meas_cov_m2 =
        utils::siValue(obs_rec.world_observation_covariance);
    const Eigen::Matrix2d initial_info =
        compute_observation_information(meas_cov_m2, config);
    const Eigen::Matrix2d clamped_info =
        clamp_information_matrix(initial_info, config);
    const Eigen::Matrix2d marginal_cov_m2 = geometry::invert_2x2_spd(clamped_info);

    const double color_weight = std::max(
        config.min_color_evidence_weight,
        static_cast<double>(obs_rec.local_observation.confidence)
    );
    const perception::ColorEstimate color_est = perception::accumulate_color_evidence(
        {0.0, 0.0, 0.0, 0.0},
        perception::ConeColor::Unknown,
        obs_rec.local_observation.color,
        color_weight
    );

    const LandmarkStatus initial_status =
        (config.min_observations_to_confirm <= 1 &&
         marginal_cov_m2.trace() <= config.max_confirmation_variance_m2)
            ? LandmarkStatus::Confirmed
            : LandmarkStatus::Tentative;

    return GlobalLandmark{
        .id = id,
        .status = initial_status,
        .position = obs_rec.world_position,
        .marginal_covariance = utils::cov2d(marginal_cov_m2),
        .latest_observation_covariance = obs_rec.world_observation_covariance,
        .information_matrix = initial_info,
        .information_vector = initial_info * z_w,
        .color = color_est.dominant_color,
        .color_evidence = color_est.evidence,
        .observation_history = {obs_rec},
        .latest_track_id = obs_rec.track_id,
        .created_pose_id = obs_rec.pose_id,
        .last_observed_pose_id = obs_rec.pose_id,
        .created_frame = obs_rec.frame_index,
        .last_observed_frame = obs_rec.frame_index,
        .observation_count = 1,
        .expected_in_fov_misses = 0
    };
}

// Marks unconfirmed Tentative landmarks as Rejected if they repeatedly fail to be observed inside
// the active camera FOV or exceed max_tentative_unseen_frames.
void reject_false_tentative_landmarks(
    std::vector<GlobalLandmark>& landmarks,
    const geometry::Pose2d& world_from_vehicle,
    uint64_t current_frame,
    const CameraCalibration& calibration,
    const GlobalMapConfig& config,
    GlobalMapDiagnostics& diag
) noexcept {
    for (GlobalLandmark& lm : landmarks) {
        if (lm.status != LandmarkStatus::Tentative ||
            lm.last_observed_frame == current_frame) {
            continue;
        }

        const utils::Position2d pos_veh =
            world_from_vehicle.inverse_transform_point(lm.position);
        const utils::Length range_m = utils::norm(pos_veh);
        const bool expected_in_fov =
            range_m <= config.expected_visibility_max_range &&
            is_within_camera_fov(
                pos_veh,
                calibration,
                config.expected_visibility_min_x,
                config.expected_visibility_fov_margin
            );

        if (expected_in_fov) {
            ++lm.expected_in_fov_misses;
        }

        const uint64_t unseen_frames = current_frame - lm.last_observed_frame;
        if (lm.expected_in_fov_misses >= config.max_tentative_in_fov_misses ||
            unseen_frames > config.max_tentative_unseen_frames) {
            lm.status = LandmarkStatus::Rejected;
            ++diag.newly_rejected_count;
        }
    }
}

// Returns true if two landmarks have ever been observed in the same video frame, meaning they
// were simultaneously visible as two distinct cones and must never be merged.
// Uses an O(1) frame-interval check followed by an O(H_a + H_b) two-pointer scan on sorted histories.
[[nodiscard]] bool have_overlapping_observation_frames(
    const GlobalLandmark& a,
    const GlobalLandmark& b
) noexcept {
    if (a.observation_history.empty() || b.observation_history.empty() ||
        a.last_observed_frame < b.created_frame ||
        b.last_observed_frame < a.created_frame) {
        return false;
    }

    size_t ia = 0;
    size_t ib = 0;
    while (ia < a.observation_history.size() && ib < b.observation_history.size()) {
        const uint64_t fa = a.observation_history[ia].frame_index;
        const uint64_t fb = b.observation_history[ib].frame_index;
        if (fa == fb) {
            return true;
        }
        if (fa < fb) {
            ++ia;
        } else {
            ++ib;
        }
    }
    return false;
}

// Returns true if two landmarks have compatible colors for duplicate resolution.
[[nodiscard]] bool have_compatible_landmark_colors(
    const GlobalLandmark& a,
    const GlobalLandmark& b
) noexcept {
    if (a.color == perception::ConeColor::Unknown ||
        b.color == perception::ConeColor::Unknown ||
        a.color == b.color) {
        return true;
    }
    return perception::is_orange_family(a.color) &&
           perception::is_orange_family(b.color);
}

// Safely merges a redundant disjoint-frame duplicate landmark into a primary landmark and marks the duplicate Rejected.
void merge_duplicate_into_primary(
    GlobalLandmark& primary,
    GlobalLandmark& duplicate,
    const GlobalMapConfig& config,
    GlobalMapDiagnostics& diag
) {
    const bool was_tentative = (primary.status == LandmarkStatus::Tentative);

    const Eigen::Matrix2d updated_info =
        primary.information_matrix +
        config.repeated_observation_information_gain * duplicate.information_matrix;
    const Eigen::Vector2d updated_eta =
        primary.information_vector +
        config.repeated_observation_information_gain * duplicate.information_vector;
    const Eigen::Vector2d fused_pos_m =
        geometry::invert_2x2_spd(updated_info) * updated_eta;

    const Eigen::Matrix2d clamped_info = clamp_information_matrix(updated_info, config);
    const Eigen::Matrix2d marginal_cov_m2 = geometry::invert_2x2_spd(clamped_info);
    primary.position = utils::pos2d(fused_pos_m);
    primary.marginal_covariance = utils::cov2d(marginal_cov_m2);
    primary.information_matrix = updated_info;
    primary.information_vector = updated_eta;

    const perception::ColorEstimate merged_color = perception::merge_color_evidence(
        primary.color_evidence,
        duplicate.color_evidence,
        primary.color
    );
    primary.color_evidence = merged_color.evidence;
    primary.color = merged_color.dominant_color;

    primary.observation_history.insert(
        primary.observation_history.end(),
        duplicate.observation_history.begin(),
        duplicate.observation_history.end()
    );
    std::ranges::sort(
        primary.observation_history,
        [](const LandmarkObservationRecord& lhs, const LandmarkObservationRecord& rhs) {
            return lhs.frame_index < rhs.frame_index;
        }
    );

    primary.observation_count =
        static_cast<uint32_t>(primary.observation_history.size());
    primary.created_frame =
        std::min(primary.created_frame, duplicate.created_frame);
    if (duplicate.last_observed_frame >= primary.last_observed_frame) {
        primary.last_observed_frame = duplicate.last_observed_frame;
        primary.last_observed_pose_id = duplicate.last_observed_pose_id;
        primary.latest_track_id = duplicate.latest_track_id;
        primary.latest_observation_covariance = duplicate.latest_observation_covariance;
    }

    if (primary.status == LandmarkStatus::Tentative &&
        primary.observation_count >= config.min_observations_to_confirm &&
        marginal_cov_m2.trace() <= config.max_confirmation_variance_m2) {
        primary.status = LandmarkStatus::Confirmed;
        if (was_tentative) {
            ++diag.newly_confirmed_count;
        }
    }

    duplicate.status = LandmarkStatus::Rejected;
    ++diag.newly_rejected_count;
    ++diag.deduplicated_count;
}

// Detects and resolves disjoint-frame duplicate landmarks that have converged to the same physical cone.
void deduplicate_converged_landmarks(
    std::vector<GlobalLandmark>& landmarks,
    const GlobalMapConfig& config,
    GlobalMapDiagnostics& diag
) {
    const double max_dup_dist_m = utils::siValue(config.duplicate_merge_max_distance);

    for (size_t i = 0; i < landmarks.size(); ++i) {
        if (!landmarks[i].is_active()) {
            continue;
        }
        for (size_t j = i + 1; j < landmarks.size(); ++j) {
            if (!landmarks[j].is_active()) {
                continue;
            }
            if (!have_compatible_landmark_colors(landmarks[i], landmarks[j])) {
                continue;
            }
            if (have_overlapping_observation_frames(landmarks[i], landmarks[j])) {
                continue;
            }

            const Eigen::Vector2d diff_m =
                utils::siValue(landmarks[i].position) - utils::siValue(landmarks[j].position);
            if (diff_m.norm() > max_dup_dist_m) {
                continue;
            }

            const Eigen::Matrix2d combined_cov =
                utils::siValue(landmarks[i].marginal_covariance) +
                utils::siValue(landmarks[j].marginal_covariance);
            const std::optional<double> d_maha =
                geometry::mahalanobis_distance_2d(diff_m, combined_cov);
            if (!d_maha.has_value() || *d_maha > config.duplicate_merge_mahalanobis_gate) {
                continue;
            }

            // Prefer keeping Confirmed over Tentative, or the landmark with more observations.
            const bool keep_i =
                (landmarks[i].status == LandmarkStatus::Confirmed &&
                 landmarks[j].status != LandmarkStatus::Confirmed) ||
                (landmarks[i].status == landmarks[j].status &&
                 landmarks[i].observation_count >= landmarks[j].observation_count);

            if (keep_i) {
                merge_duplicate_into_primary(landmarks[i], landmarks[j], config, diag);
            } else {
                merge_duplicate_into_primary(landmarks[j], landmarks[i], config, diag);
                break;
            }
        }
    }
}

// Collects current-frame matched track observations and projects them into the world frame.
[[nodiscard]] std::vector<ProjectedFrameObservation> project_current_frame_observations(
    const std::vector<tracking::ConeTrack>& tracks,
    const odometry::OdometryResult& odometry,
    utils::PoseId current_pose_id,
    const GlobalMapConfig& config
) {
    const Eigen::Matrix3d world_pose_cov =
        extract_bounded_world_pose_covariance(odometry, config);

    std::vector<ProjectedFrameObservation> frame_obs;
    frame_obs.reserve(tracks.size());

    for (const tracking::ConeTrack& track : tracks) {
        if (track.missed_frames > 0 || !track.matched_detection_id.has_value()) {
            continue;
        }
        LocalConeObservation local_obs = track.latest_observation;
        if (local_obs.color == perception::ConeColor::Unknown &&
            track.color != perception::ConeColor::Unknown) {
            local_obs.color = track.color;
        }

        frame_obs.push_back(ProjectedFrameObservation{
            .track_id = track.id,
            .track_state = track.state,
            .track_hits = track.total_hits,
            .record = project_observation_to_world(
                local_obs,
                track.id,
                current_pose_id,
                odometry.frame_index,
                odometry.current_pose,
                world_pose_cov,
                config.cone_base_sigma_floor
            )
        });
    }
    return frame_obs;
}

// Applies classified associations by fusing matched observations, recording ambiguous rejections,
// and initializing new Tentative landmarks for eligible unmatched observations.
[[nodiscard]] std::vector<FrameLandmarkAssociation> apply_landmark_associations(
    std::vector<GlobalLandmark>& stored_landmarks,
    uint64_t& next_landmark_id,
    const LandmarkAssociationMatrices& matrices,
    const std::vector<ProjectedFrameObservation>& frame_obs,
    const tracking::GatedAssociationResult& classification,
    bool can_initialize_new_landmarks,
    const GlobalMapConfig& config,
    GlobalMapDiagnostics& diag
) {
    std::vector<FrameLandmarkAssociation> associations;
    associations.reserve(frame_obs.size());
    const double max_init_range_m = utils::siValue(config.max_initialization_range);

    for (size_t c = 0; c < frame_obs.size(); ++c) {
        const ProjectedFrameObservation& obs = frame_obs[c];

        if (const std::optional<size_t> active_idx = classification.col_matched_row[c]) {
            const size_t lm_idx = matrices.active_landmark_indices[*active_idx];
            GlobalLandmark& lm = stored_landmarks[lm_idx];

            fuse_observation_into_landmark(
                lm,
                obs.record,
                classification.col_mahalanobis[c],
                config,
                diag
            );
            ++diag.matched_count;

            associations.push_back(FrameLandmarkAssociation{
                .track_id = obs.track_id,
                .detection_id = obs.record.detection_id,
                .landmark_id = lm.id,
                .landmark_status = lm.status,
                .outcome = LandmarkAssociationOutcome::MatchedExisting,
                .world_observation_position = obs.record.world_position,
                .world_observation_covariance = obs.record.world_observation_covariance,
                .mahalanobis_distance = classification.col_mahalanobis[c]
            });
            continue;
        }

        if (const std::optional<size_t> comp_active_idx = classification.col_ambiguous_row[c]) {
            const GlobalLandmark& comp_lm =
                stored_landmarks[matrices.active_landmark_indices[*comp_active_idx]];
            ++diag.ambiguous_count;
            associations.push_back(FrameLandmarkAssociation{
                .track_id = obs.track_id,
                .detection_id = obs.record.detection_id,
                .landmark_id = comp_lm.id,
                .landmark_status = comp_lm.status,
                .outcome = LandmarkAssociationOutcome::AmbiguousRejected,
                .world_observation_position = obs.record.world_position,
                .world_observation_covariance = obs.record.world_observation_covariance,
                .mahalanobis_distance = classification.col_mahalanobis[c]
            });
            continue;
        }

        const double local_range_m =
            utils::siValue(utils::norm(obs.record.local_observation.position));
        const double local_var_trace_m2 =
            utils::siValue(obs.record.local_observation.covariance).trace();
        const bool track_ready_for_init =
            (obs.track_hits >= config.min_track_hits_to_initialize) ||
            (obs.track_state == tracking::TrackState::Confirmed) ||
            (config.min_observations_to_confirm <= 1);

        if (!can_initialize_new_landmarks ||
            !track_ready_for_init ||
            local_range_m > max_init_range_m ||
            local_var_trace_m2 > config.max_initialization_variance_m2) {
            associations.push_back(FrameLandmarkAssociation{
                .track_id = obs.track_id,
                .detection_id = obs.record.detection_id,
                .landmark_id = std::nullopt,
                .landmark_status = LandmarkStatus::Tentative,
                .outcome = can_initialize_new_landmarks
                    ? LandmarkAssociationOutcome::OutOfInitializationRange
                    : LandmarkAssociationOutcome::UnobservablePoseSkipped,
                .world_observation_position = obs.record.world_position,
                .world_observation_covariance = obs.record.world_observation_covariance,
                .mahalanobis_distance = 0.0
            });
            continue;
        }

        const utils::LandmarkId new_id{next_landmark_id++};
        GlobalLandmark new_lm = create_initial_landmark(new_id, obs.record, config);
        const LandmarkStatus initial_status = new_lm.status;
        if (initial_status == LandmarkStatus::Confirmed) {
            ++diag.newly_confirmed_count;
        }
        stored_landmarks.push_back(std::move(new_lm));
        ++diag.new_landmarks_count;

        associations.push_back(FrameLandmarkAssociation{
            .track_id = obs.track_id,
            .detection_id = obs.record.detection_id,
            .landmark_id = new_id,
            .landmark_status = initial_status,
            .outcome = LandmarkAssociationOutcome::InitializedNew,
            .world_observation_position = obs.record.world_position,
            .world_observation_covariance = obs.record.world_observation_covariance,
            .mahalanobis_distance = 0.0
        });
    }

    return associations;
}

// Tallies final status counts across all stored landmarks.
void tally_landmark_status_counts(
    const std::vector<GlobalLandmark>& landmarks,
    GlobalMapDiagnostics& diag
) noexcept {
    for (const GlobalLandmark& lm : landmarks) {
        if (lm.status == LandmarkStatus::Confirmed) {
            ++diag.confirmed_landmarks;
        } else if (lm.status == LandmarkStatus::Tentative) {
            ++diag.tentative_landmarks;
        } else {
            ++diag.rejected_landmarks;
        }
    }
}

} // namespace

Eigen::Matrix2d condition_cone_covariance_2d(
    const Eigen::Matrix2d& raw_cov_m2,
    utils::Length min_positional_sigma,
    double cross_ray_variance_fraction
) noexcept {
    const Eigen::Matrix2d sym = 0.5 * (raw_cov_m2 + raw_cov_m2.transpose());
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> solver(sym);
    if (solver.info() != Eigen::Success) {
        return sym;
    }

    const double min_sigma_m = std::max(1.0e-5, utils::siValue(min_positional_sigma));
    const double min_var_m2 = min_sigma_m * min_sigma_m;
    const double cross_fraction = std::clamp(cross_ray_variance_fraction, 0.0, 1.0);

    Eigen::Vector2d evals = solver.eigenvalues();
    evals(1) = std::max(evals(1), min_var_m2);
    evals(0) = std::max({evals(0), cross_fraction * evals(1), min_var_m2});

    const Eigen::Matrix2d& evecs = solver.eigenvectors();
    return (evecs * evals.asDiagonal() * evecs.transpose()).eval();
}

const char* landmark_status_to_label(LandmarkStatus status) noexcept {
    switch (status) {
        case LandmarkStatus::Tentative:
            return "TENT";
        case LandmarkStatus::Confirmed:
            return "CONF";
        case LandmarkStatus::Rejected:
            return "REJ";
    }
    return "TENT";
}

const char* landmark_association_outcome_to_label(
    LandmarkAssociationOutcome outcome
) noexcept {
    switch (outcome) {
        case LandmarkAssociationOutcome::MatchedExisting:
            return "MATCH";
        case LandmarkAssociationOutcome::InitializedNew:
            return "NEW";
        case LandmarkAssociationOutcome::AmbiguousRejected:
            return "AMB";
        case LandmarkAssociationOutcome::OutOfInitializationRange:
            return "OUT_OF_RANGE";
        case LandmarkAssociationOutcome::UnobservablePoseSkipped:
            return "UNOBSERVABLE_POSE";
    }
    return "NEW";
}

LandmarkObservationRecord project_observation_to_world(
    const LocalConeObservation& local_obs,
    utils::TrackId track_id,
    utils::PoseId pose_id,
    uint64_t frame_index,
    const geometry::Pose2d& world_from_vehicle,
    const Eigen::Matrix3d& local_pose_covariance,
    utils::Length cone_base_sigma_floor
) noexcept {
    const double base_floor_m = utils::siValue(cone_base_sigma_floor);
    Eigen::Matrix2d local_cov_m2 = utils::siValue(local_obs.covariance);
    local_cov_m2.diagonal().array() += base_floor_m * base_floor_m;

    const utils::Position2d world_pos =
        world_from_vehicle.transform_point(local_obs.position);
    const utils::Covariance2d world_cov = geometry::propagate_point_covariance(
        world_from_vehicle,
        local_pose_covariance,
        local_obs.position,
        utils::cov2d(local_cov_m2)
    );

    return LandmarkObservationRecord{
        .pose_id = pose_id,
        .frame_index = frame_index,
        .track_id = track_id,
        .detection_id = local_obs.detection_id,
        .local_observation = local_obs,
        .world_position = world_pos,
        .world_observation_covariance = world_cov
    };
}

GlobalConeMap::GlobalConeMap(
    const CameraCalibration& calibration,
    const GlobalMapConfig& config
)
    : calibration(calibration),
      config(config) {}

void GlobalConeMap::reset() noexcept {
    this->stored_landmarks.clear();
}

void GlobalConeMap::sync_optimized_landmarks(
    std::span<const OptimizedLandmarkEstimate> optimized_landmarks
) {
    if (optimized_landmarks.empty() || this->stored_landmarks.empty()) {
        return;
    }

    std::unordered_map<utils::LandmarkId, size_t> idx_by_id;
    idx_by_id.reserve(this->stored_landmarks.size());
    for (size_t i = 0; i < this->stored_landmarks.size(); ++i) {
        if (this->stored_landmarks[i].is_active()) {
            idx_by_id.emplace(this->stored_landmarks[i].id, i);
        }
    }

    for (const OptimizedLandmarkEstimate& opt : optimized_landmarks) {
        const auto it = idx_by_id.find(opt.id);
        if (it == idx_by_id.end()) {
            continue;
        }
        GlobalLandmark& lm = this->stored_landmarks[it->second];
        const Eigen::Vector2d opt_pos_m = utils::siValue(opt.position);
        const Eigen::Matrix2d opt_cov_m2 = utils::siValue(opt.marginal_covariance);
        if (!opt_pos_m.allFinite() || !opt_cov_m2.allFinite()) {
            continue;
        }

        lm.position = opt.position;
        lm.marginal_covariance = opt.marginal_covariance;
        lm.information_vector = lm.information_matrix * opt_pos_m;

        if (lm.status == LandmarkStatus::Tentative &&
            lm.observation_count >= this->config.min_observations_to_confirm &&
            opt_cov_m2.trace() <= this->config.max_confirmation_variance_m2) {
            lm.status = LandmarkStatus::Confirmed;
        }
    }
}

GlobalMapResult GlobalConeMap::update(
    const std::vector<tracking::ConeTrack>& tracks,
    const odometry::OdometryResult& odometry
) {
    const uint64_t current_frame = odometry.frame_index;
    GlobalMapDiagnostics diag;
    diag.frame_index = current_frame;

    const bool pose_valid_for_mapping =
        this->calibration.has_observable_metric_scale() &&
        odometry.estimator_state != odometry::EstimatorState::Lost &&
        (odometry.pose_observable ||
         current_frame == 1 ||
         odometry.estimator_state == odometry::EstimatorState::Degraded);

    const bool can_initialize_new_landmarks =
        this->calibration.has_observable_metric_scale() &&
        odometry.estimator_state != odometry::EstimatorState::Lost &&
        (odometry.pose_observable || current_frame == 1);

    const utils::PoseId current_pose_id = odometry.latest_node.has_value()
        ? odometry.latest_node->pose_id
        : utils::PoseId{current_frame};

    // 1. Project active current-frame cone observations into the world frame.
    const std::vector<ProjectedFrameObservation> frame_obs =
        project_current_frame_observations(tracks, odometry, current_pose_id, this->config);

    if (!pose_valid_for_mapping) {
        std::vector<FrameLandmarkAssociation> skipped;
        skipped.reserve(frame_obs.size());
        for (const ProjectedFrameObservation& obs : frame_obs) {
            skipped.push_back(FrameLandmarkAssociation{
                .track_id = obs.track_id,
                .detection_id = obs.record.detection_id,
                .landmark_id = std::nullopt,
                .landmark_status = LandmarkStatus::Tentative,
                .outcome = LandmarkAssociationOutcome::UnobservablePoseSkipped,
                .world_observation_position = obs.record.world_position,
                .world_observation_covariance = obs.record.world_observation_covariance,
                .mahalanobis_distance = 0.0
            });
        }

        tally_landmark_status_counts(this->stored_landmarks, diag);
        return GlobalMapResult{
            .landmarks = this->stored_landmarks,
            .associations = std::move(skipped),
            .diagnostics = diag
        };
    }

    // 2. Build world-frame association matrices and solve global 1-to-1 bipartite matching.
    const LandmarkAssociationMatrices matrices = build_landmark_association_matrices(
        this->stored_landmarks,
        frame_obs,
        current_frame,
        this->config
    );
    const double max_valid_cost =
        this->config.continuity_mahalanobis_gate +
        this->config.low_confidence_color_mismatch_penalty +
        this->config.tentative_landmark_cost_bias;
    const std::vector<tracking::AssignmentPair> candidate_matches =
        tracking::solve_hungarian(matrices.cost_matrix, max_valid_cost);

    // 3. Classify candidate matches into unambiguous associations vs. ambiguity rejections.
    const tracking::GatedAssociationResult classification =
        classify_landmark_associations(
            this->stored_landmarks,
            matrices,
            frame_obs,
            candidate_matches,
            this->config
        );

    // 4. Fuse unambiguous matches and initialize new Tentative landmarks for valid unmatched observations.
    std::vector<FrameLandmarkAssociation> associations = apply_landmark_associations(
        this->stored_landmarks,
        this->next_landmark_id,
        matrices,
        frame_obs,
        classification,
        can_initialize_new_landmarks,
        this->config,
        diag
    );

    // 5. Reject unconfirmed Tentative landmarks that are repeatedly missed inside the active camera FOV,
    // and safely deduplicate disjoint-frame landmarks that have converged onto the same physical cone.
    if (can_initialize_new_landmarks) {
        reject_false_tentative_landmarks(
            this->stored_landmarks,
            odometry.current_pose,
            current_frame,
            this->calibration,
            this->config,
            diag
        );
        deduplicate_converged_landmarks(
            this->stored_landmarks,
            this->config,
            diag
        );
    }

    tally_landmark_status_counts(this->stored_landmarks, diag);

    return GlobalMapResult{
        .landmarks = this->stored_landmarks,
        .associations = std::move(associations),
        .diagnostics = diag
    };
}

} // namespace mapping

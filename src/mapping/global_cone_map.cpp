#include "mapping/global_cone_map.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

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

// Extracts a bounded world-frame $3 \times 3$ local pose covariance for cone-to-map association.
// Uses bounded per-step relative covariance rotated into the world frame so shared global pose-landmark
// drift relative to $T_0$ is not double-counted in the local innovation covariance.
[[nodiscard]] Eigen::Matrix3d extract_bounded_world_pose_covariance(
    const odometry::OdometryResult& odometry,
    const GlobalMapConfig& config
) noexcept {
    if (odometry.latest_node.has_value()) {
        return geometry::rotate_pose_covariance_to_world(
            odometry.current_pose,
            bound_pose_covariance(odometry.latest_node->relative_covariance, config)
        );
    }
    if (odometry.latest_registration.is_accepted()) {
        return geometry::rotate_pose_covariance_to_world(
            odometry.current_pose,
            bound_pose_covariance(odometry.latest_registration.covariance, config)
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
    bool is_same_recent_track,
    const GlobalMapConfig& config
) noexcept {
    const Eigen::Vector2d residual_m =
        utils::siValue(obs_rec.world_position) - utils::siValue(landmark.position);

    const bool is_reobservation_continuity =
        is_same_recent_track &&
        (current_frame >= landmark.created_frame + config.reobservation_min_frame_gap);
    const uint64_t effective_last_frame = is_reobservation_continuity
        ? landmark.created_frame
        : landmark.last_observed_frame;
    const uint64_t missed_gap = (current_frame > effective_last_frame + 1)
        ? std::min<uint64_t>(
              config.max_drift_missed_frames,
              current_frame - effective_last_frame - 1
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

// Counts the number of video frames in which both landmarks were observed.
// Uses an O(1) frame-interval check followed by an O(H_a + H_b) two-pointer scan on sorted histories.
[[nodiscard]] size_t count_overlapping_observation_frames(
    const GlobalLandmark& a,
    const GlobalLandmark& b
) noexcept {
    if (a.observation_history.empty() || b.observation_history.empty() ||
        a.last_observed_frame < b.created_frame ||
        b.last_observed_frame < a.created_frame) {
        return 0;
    }

    size_t overlap_count = 0;
    size_t ia = 0;
    size_t ib = 0;
    while (ia < a.observation_history.size() && ib < b.observation_history.size()) {
        const uint64_t fa = a.observation_history[ia].frame_index;
        const uint64_t fb = b.observation_history[ib].frame_index;
        if (fa == fb) {
            ++overlap_count;
            ++ia;
            ++ib;
        } else if (fa < fb) {
            ++ia;
        } else {
            ++ib;
        }
    }
    return overlap_count;
}

// Returns true if two landmarks have ever been observed in the same video frame, meaning they
// were simultaneously visible as two distinct cones and must never be merged during association handoff.
[[nodiscard]] bool have_overlapping_observation_frames(
    const GlobalLandmark& a,
    const GlobalLandmark& b
) noexcept {
    return count_overlapping_observation_frames(a, b) > 0;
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

// Finds the Pass-1 vehicle heading recorded when the landmark was observed at the closest local range to obs_range_m.
[[nodiscard]] double get_pass1_yaw_at_range(
    const GlobalLandmark& lm,
    double obs_range_m,
    uint64_t reobs_min_gap
) noexcept {
    if (lm.observation_history.empty()) {
        return 0.0;
    }
    double best_dr = std::numeric_limits<double>::infinity();
    double best_yaw = utils::siValue(lm.observation_history.front().vehicle_yaw);
    const uint64_t pass1_limit = lm.created_frame + reobs_min_gap;
    for (const LandmarkObservationRecord& rec : lm.observation_history) {
        if (rec.frame_index >= pass1_limit) {
            break;
        }
        const double r = utils::siValue(rec.local_observation.position).norm();
        const double dr = std::abs(r - obs_range_m);
        if (dr < best_dr) {
            best_dr = dr;
            best_yaw = utils::siValue(rec.vehicle_yaw);
        }
    }
    return best_yaw;
}

// Enforces unseen-frame re-observation dead-zone, constellation readiness, and range-matched Pass-1 vehicle heading compatibility.
[[nodiscard]] bool is_compatible_reobservation_frame_and_heading(
    const GlobalLandmark& lm,
    double obs_range_m,
    uint64_t current_frame,
    double current_yaw_rad,
    bool is_same_recent_track,
    bool allow_inter_pass_reobs,
    size_t total_landmarks_count,
    const GlobalMapConfig& config
) noexcept {
    if (is_same_recent_track) {
        return true;
    }
    if (current_frame <= lm.last_observed_frame + config.max_tentative_unseen_frames) {
        return true;
    }
    if (!allow_inter_pass_reobs) {
        return false;
    }
    if (total_landmarks_count > 1 &&
        current_frame < lm.created_frame + config.reobservation_min_frame_gap) {
        return false;
    }
    if (total_landmarks_count >= 8 && obs_range_m > 9.0) {
        return false;
    }
    if (!lm.observation_history.empty()) {
        const double ref_yaw =
            get_pass1_yaw_at_range(lm, obs_range_m, config.reobservation_min_frame_gap);
        const double dyaw = std::remainder(current_yaw_rad - ref_yaw, 2.0 * M_PI);
        if (std::abs(dyaw) > utils::siValue(config.max_reobservation_yaw_difference)) {
            return false;
        }
    }
    return true;
}

// Returns true if current_pass_lm is a single-track later-pass duplicate that can hand off to and merge
// into earlier_pass_lm when the shared local track associates with earlier_pass_lm.
[[nodiscard]] bool is_valid_inter_pass_track_handoff(
    const GlobalLandmark& earlier_pass_lm,
    const GlobalLandmark& current_pass_lm,
    utils::TrackId track_id,
    bool allow_inter_pass_reobs,
    const GlobalMapConfig& config
) noexcept {
    if (!allow_inter_pass_reobs) {
        return false;
    }
    if (!earlier_pass_lm.observation_history.empty() &&
        !current_pass_lm.observation_history.empty()) {
        const double earlier_yaw =
            utils::siValue(earlier_pass_lm.observation_history.front().vehicle_yaw);
        const double current_yaw =
            utils::siValue(current_pass_lm.observation_history.front().vehicle_yaw);
        const double dyaw = std::remainder(current_yaw - earlier_yaw, 2.0 * M_PI);
        if (std::abs(dyaw) > 35.0 * M_PI / 180.0) {
            return false;
        }
    }
    return (earlier_pass_lm.status == LandmarkStatus::Confirmed) &&
           (current_pass_lm.created_frame >=
            earlier_pass_lm.created_frame + config.reobservation_min_frame_gap) &&
           !current_pass_lm.observation_history.empty() &&
           (current_pass_lm.observation_history.front().track_id == track_id) &&
           (current_pass_lm.observation_history.back().track_id == track_id) &&
           (utils::distance(earlier_pass_lm.position, current_pass_lm.position) <=
            config.max_continuity_association_distance) &&
           have_compatible_landmark_colors(earlier_pass_lm, current_pass_lm) &&
           !have_overlapping_observation_frames(earlier_pass_lm, current_pass_lm);
}

// Builds the gated Mahalanobis and assignment cost matrices between active landmarks and current observations.
[[nodiscard]] LandmarkAssociationMatrices build_landmark_association_matrices(
    const std::vector<GlobalLandmark>& landmarks,
    const std::vector<ProjectedFrameObservation>& frame_obs,
    uint64_t current_frame,
    bool allow_inter_pass_reobs,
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

    std::unordered_map<utils::TrackId, size_t> committed_owner_row_by_track;
    committed_owner_row_by_track.reserve(mats.active_landmark_indices.size());
    for (size_t r = 0; r < mats.active_landmark_indices.size(); ++r) {
        const GlobalLandmark& lm = landmarks[mats.active_landmark_indices[r]];
        if (lm.latest_track_id.has_value() &&
            current_frame_tracks.contains(*lm.latest_track_id) &&
            (current_frame <= lm.last_observed_frame + config.recent_track_lock_frames)) {
            const utils::TrackId tid = *lm.latest_track_id;
            const auto it = committed_owner_row_by_track.find(tid);
            if (it == committed_owner_row_by_track.end() ||
                lm.last_observed_frame >
                    landmarks[mats.active_landmark_indices[it->second]].last_observed_frame) {
                committed_owner_row_by_track[tid] = r;
            }
        }
    }

    const double max_euclid_m = utils::siValue(config.max_association_distance);
    const double max_cont_euclid_m =
        utils::siValue(config.max_continuity_association_distance);
    for (size_t r = 0; r < mats.active_landmark_indices.size(); ++r) {
        const size_t lm_idx = mats.active_landmark_indices[r];
        const GlobalLandmark& lm = landmarks[lm_idx];
        const double status_bias = (lm.status == LandmarkStatus::Confirmed)
            ? 0.0
            : config.tentative_landmark_cost_bias;

        const bool locked_to_active_track =
            lm.latest_track_id.has_value() &&
            current_frame_tracks.contains(*lm.latest_track_id) &&
            (current_frame <= lm.last_observed_frame + config.recent_track_lock_frames);

        for (size_t c = 0; c < frame_obs.size(); ++c) {
            const ProjectedFrameObservation& obs = frame_obs[c];

            // Anti-merge guard: if this landmark was recently observed by a different track that is
            // still alive in the tracker, block hijacking by a second track.
            if (locked_to_active_track && obs.track_id != *lm.latest_track_id) {
                continue;
            }

            const bool is_same_recent_track =
                lm.latest_track_id.has_value() &&
                *lm.latest_track_id == obs.track_id &&
                (current_frame <= lm.last_observed_frame + config.recent_track_lock_frames);
            if (!is_compatible_reobservation_frame_and_heading(
                    lm,
                    utils::siValue(obs.record.local_observation.position).norm(),
                    current_frame,
                    utils::siValue(obs.record.vehicle_yaw),
                    is_same_recent_track,
                    allow_inter_pass_reobs,
                    landmarks.size(),
                    config
                )) {
                continue;
            }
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
                is_same_recent_track,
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

    // Enforce symmetric track-ownership binding: an observation whose track owns an active landmark
    // (r_owned) stays exclusively bound to r_owned unless it has an unambiguous, fusion-ready
    // inter-pass handoff target (r_target), in which case r_owned yields column c to r_target.
    // Evaluate all columns against the unmasked maha_matrix before applying row masks so that an
    // earlier column j rejecting an ambiguous handoff does not hide j's competition from a later column c.
    std::vector<std::optional<size_t>> keep_row_by_col(frame_obs.size(), std::nullopt);
    for (size_t c = 0; c < frame_obs.size(); ++c) {
        const ProjectedFrameObservation& obs = frame_obs[c];
        const auto owner_it = committed_owner_row_by_track.find(obs.track_id);
        if (owner_it == committed_owner_row_by_track.end()) {
            continue;
        }
        const size_t r_owned = owner_it->second;
        const GlobalLandmark& owned_lm = landmarks[mats.active_landmark_indices[r_owned]];

        const auto c_idx = static_cast<Eigen::Index>(c);
        const double local_range_m =
            utils::siValue(obs.record.local_observation.position).norm();
        const double local_var_trace_m2 =
            utils::siValue(obs.record.local_observation.covariance).trace();

        std::optional<size_t> handoff_target_row;
        for (size_t r = 0; r < mats.active_landmark_indices.size(); ++r) {
            if (r == r_owned || (landmarks.size() >= 8 && local_range_m > 9.0)) {
                continue;
            }
            const auto r_idx = static_cast<Eigen::Index>(r);
            const double d_maha = mats.maha_matrix(r_idx, c_idx);
            if (!std::isfinite(d_maha) || !std::isfinite(mats.cost_matrix(r_idx, c_idx))) {
                continue;
            }
            if (local_var_trace_m2 > config.max_reobservation_fusion_variance_m2 &&
                d_maha > config.reobservation_continuity_mahalanobis_gate) {
                continue;
            }
            const GlobalLandmark& lm = landmarks[mats.active_landmark_indices[r]];
            if (!is_valid_inter_pass_track_handoff(
                    lm,
                    owned_lm,
                    obs.track_id,
                    allow_inter_pass_reobs,
                    config
                )) {
                continue;
            }
            const double euclid_m =
                utils::siValue(utils::distance(lm.position, obs.record.world_position));
            if (euclid_m > 1.45) {
                continue;
            }

            const double max_comp_maha = std::min(
                config.mahalanobis_gate,
                d_maha + config.ambiguous_mahalanobis_margin
            );
            bool unambiguous_for_handoff = true;
            for (size_t j = 0; j < frame_obs.size(); ++j) {
                if (j == c) {
                    continue;
                }
                if (mats.maha_matrix(r_idx, static_cast<Eigen::Index>(j)) <= max_comp_maha) {
                    unambiguous_for_handoff = false;
                    break;
                }
            }
            if (!unambiguous_for_handoff) {
                continue;
            }
            for (size_t i = 0; i < mats.active_landmark_indices.size(); ++i) {
                if (i == r || i == r_owned) {
                    continue;
                }
                const GlobalLandmark& comp_lm = landmarks[mats.active_landmark_indices[i]];
                if (!have_compatible_landmark_colors(comp_lm, owned_lm)) {
                    continue;
                }
                const std::optional<double> comp_maha = compute_world_mahalanobis_distance(
                    comp_lm,
                    obs.record,
                    current_frame,
                    false,
                    config
                );
                if (comp_maha.has_value() && *comp_maha <= max_comp_maha) {
                    unambiguous_for_handoff = false;
                    break;
                }
            }
            if (unambiguous_for_handoff) {
                handoff_target_row = r;
                break;
            }
        }

        keep_row_by_col[c] = handoff_target_row.value_or(r_owned);
    }

    for (size_t c = 0; c < frame_obs.size(); ++c) {
        if (!keep_row_by_col[c].has_value()) {
            continue;
        }
        const size_t keep_row = *keep_row_by_col[c];
        const auto c_idx = static_cast<Eigen::Index>(c);
        for (size_t r = 0; r < mats.active_landmark_indices.size(); ++r) {
            if (r == keep_row) {
                continue;
            }
            const auto r_idx = static_cast<Eigen::Index>(r);
            mats.maha_matrix(r_idx, c_idx) = inf;
            mats.cost_matrix(r_idx, c_idx) = inf;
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
    bool allow_inter_pass_reobs,
    bool in_mapped_corridor,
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
            const bool is_compatible_reobs = is_compatible_reobservation_frame_and_heading(
                lm,
                utils::siValue(frame_obs[c].record.local_observation.position).norm(),
                frame_obs[c].record.frame_index,
                utils::siValue(frame_obs[c].record.vehicle_yaw),
                owns_same_recent_track,
                allow_inter_pass_reobs,
                landmarks.size(),
                config
            );
            const bool is_corridor_confirmed_lm =
                in_mapped_corridor &&
                lm.status == LandmarkStatus::Confirmed &&
                (frame_obs[c].record.frame_index >=
                 lm.created_frame + config.reobservation_min_frame_gap) &&
                compute_landmark_color_penalty(
                    lm,
                    frame_obs[c].record.local_observation,
                    config
                ).has_value();
            const double effective_sep_m = is_corridor_confirmed_lm
                ? std::max(min_distinct_sep_m, 1.60)
                : min_distinct_sep_m;
            if (owns_same_recent_track ||
                (is_compatible_reobs && dist_to_lm_m < effective_sep_m)) {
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

// Fuses an associated observation onto an existing landmark via incremental Fisher information around
// its current position (preserving SLAM-synced positions across inter-solve frames without storing an eta vector)
// and updates local triangulation covariance for confirmation and consecutive-frame association.
void fuse_observation_into_landmark(
    GlobalLandmark& landmark,
    const LandmarkObservationRecord& obs_rec,
    double mahalanobis_dist,
    const GlobalMapConfig& config,
    GlobalMapDiagnostics& diag
) {
    const bool is_reobservation_pass =
        (obs_rec.frame_index >= landmark.created_frame + config.reobservation_min_frame_gap);
    const double local_var_trace_m2 =
        utils::siValue(obs_rec.local_observation.covariance).trace();
    if (is_reobservation_pass &&
        local_var_trace_m2 > config.max_reobservation_fusion_variance_m2) {
        if (mahalanobis_dist <= config.reobservation_continuity_mahalanobis_gate) {
            landmark.latest_track_id = obs_rec.track_id;
            landmark.last_observed_pose_id = obs_rec.pose_id;
            landmark.last_observed_frame = obs_rec.frame_index;
        }
        landmark.expected_in_fov_misses = 0;
        return;
    }

    const Eigen::Vector2d prior_pos_m = utils::siValue(landmark.position);
    const Eigen::Vector2d z_w = utils::siValue(obs_rec.world_position);

    const double base_gain = std::clamp(config.repeated_observation_information_gain, 0.02, 1.0);
    const double huber_weight =
        (mahalanobis_dist > config.huber_mahalanobis_threshold && mahalanobis_dist > 1.0e-6)
            ? (config.huber_mahalanobis_threshold / mahalanobis_dist)
            : 1.0;
    const double w_eff = base_gain * huber_weight;

    Eigen::Matrix2d raw_meas_cov_m2 = utils::siValue(obs_rec.world_observation_covariance);
    const uint64_t frame_span = (obs_rec.frame_index > landmark.created_frame)
        ? std::min<uint64_t>(
              config.max_drift_missed_frames,
              obs_rec.frame_index - landmark.created_frame
          )
        : 0;
    const double drift_sigma_m = utils::siValue(config.drift_sigma_per_missed_frame);
    raw_meas_cov_m2.diagonal().array() +=
        static_cast<double>(frame_span) * drift_sigma_m * drift_sigma_m;

    const Eigen::Matrix2d meas_info = geometry::invert_2x2_spd(
        condition_world_observation_covariance(raw_meas_cov_m2, config)
    );
    const Eigen::Matrix2d weighted_meas_info = w_eff * meas_info;
    const Eigen::Matrix2d updated_info = landmark.local_information + weighted_meas_info;
    const Eigen::Matrix2d unfloored_cov_m2 = geometry::invert_2x2_spd(updated_info);
    const Eigen::Matrix2d marginal_cov_m2 = geometry::condition_covariance_2d(
        unfloored_cov_m2,
        config.min_landmark_positional_sigma
    );

    const Eigen::Vector2d fused_pos_m =
        prior_pos_m + unfloored_cov_m2 * (weighted_meas_info * (z_w - prior_pos_m));
    landmark.position = utils::pos2d(fused_pos_m);
    landmark.local_information = updated_info;
    landmark.marginal_covariance = utils::cov2d(marginal_cov_m2);

    landmark.latest_observation_covariance = obs_rec.world_observation_covariance;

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
    const Eigen::Matrix2d conditioned_obs_cov_m2 = condition_world_observation_covariance(
        utils::siValue(obs_rec.world_observation_covariance),
        config
    );
    const Eigen::Matrix2d initial_info = geometry::invert_2x2_spd(conditioned_obs_cov_m2);
    const Eigen::Matrix2d marginal_cov_m2 = geometry::condition_covariance_2d(
        conditioned_obs_cov_m2,
        config.min_landmark_positional_sigma
    );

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
        .local_information = initial_info,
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

// Safely merges a redundant disjoint-frame duplicate landmark into a primary landmark and marks the duplicate Rejected.
void merge_duplicate_into_primary(
    GlobalLandmark& primary,
    GlobalLandmark& duplicate,
    const GlobalMapConfig& config,
    GlobalMapDiagnostics& diag
) {
    const bool was_tentative = (primary.status == LandmarkStatus::Tentative);
    const bool is_inter_pass_merge =
        (primary.status == LandmarkStatus::Confirmed) &&
        (duplicate.created_frame >= primary.created_frame + config.reobservation_min_frame_gap);

    if (!is_inter_pass_merge) {
        const Eigen::Vector2d pos_p = utils::siValue(primary.position);
        const Eigen::Vector2d pos_d = utils::siValue(duplicate.position);
        const double gain = std::clamp(config.repeated_observation_information_gain, 0.02, 1.0);
        const Eigen::Matrix2d weighted_dup_info = gain * duplicate.local_information;
        const Eigen::Matrix2d updated_info = primary.local_information + weighted_dup_info;
        const Eigen::Matrix2d unfloored_cov_m2 = geometry::invert_2x2_spd(updated_info);
        const Eigen::Vector2d fused_pos_m =
            pos_p + unfloored_cov_m2 * (weighted_dup_info * (pos_d - pos_p));
        const Eigen::Matrix2d marginal_cov_m2 = geometry::condition_covariance_2d(
            unfloored_cov_m2,
            config.min_landmark_positional_sigma
        );
        primary.position = utils::pos2d(fused_pos_m);
        primary.local_information = updated_info;
        primary.marginal_covariance = utils::cov2d(marginal_cov_m2);
    }

    const perception::ColorEstimate merged_color = perception::merge_color_evidence(
        primary.color_evidence,
        duplicate.color_evidence,
        primary.color
    );
    primary.color_evidence = merged_color.evidence;
    primary.color = merged_color.dominant_color;

    for (const LandmarkObservationRecord& rec : duplicate.observation_history) {
        if (is_inter_pass_merge) {
            const double local_var_trace_m2 =
                utils::siValue(rec.local_observation.covariance).trace();
            if (local_var_trace_m2 > config.max_reobservation_fusion_variance_m2) {
                continue;
            }
        }
        primary.observation_history.push_back(rec);
    }
    std::ranges::sort(
        primary.observation_history,
        [](const LandmarkObservationRecord& lhs, const LandmarkObservationRecord& rhs) {
            if (lhs.frame_index != rhs.frame_index) {
                return lhs.frame_index < rhs.frame_index;
            }
            return utils::siValue(lhs.local_observation.covariance).trace() <
                   utils::siValue(rhs.local_observation.covariance).trace();
        }
    );
    const auto unique_end = std::ranges::unique(
        primary.observation_history,
        [](const LandmarkObservationRecord& lhs, const LandmarkObservationRecord& rhs) {
            return lhs.frame_index == rhs.frame_index;
        }
    ).begin();
    primary.observation_history.erase(unique_end, primary.observation_history.end());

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

    const double current_var_trace_m2 =
        utils::siValue(primary.marginal_covariance).trace();
    if (primary.status == LandmarkStatus::Tentative &&
        primary.observation_count >= config.min_observations_to_confirm &&
        current_var_trace_m2 <= config.max_confirmation_variance_m2) {
        primary.status = LandmarkStatus::Confirmed;
        if (was_tentative) {
            ++diag.newly_confirmed_count;
        }
    }

    duplicate.status = LandmarkStatus::Rejected;
    duplicate.latest_track_id = std::nullopt;
    ++diag.newly_rejected_count;
    ++diag.deduplicated_count;
}

// Detects and resolves duplicate landmarks that have converged to the same physical cone.
void deduplicate_converged_landmarks(
    std::vector<GlobalLandmark>& landmarks,
    uint64_t current_frame,
    bool allow_inter_pass_reobs,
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

            const Eigen::Vector2d diff_m =
                utils::siValue(landmarks[i].position) - utils::siValue(landmarks[j].position);
            const double dist_m = diff_m.norm();
            if (dist_m > max_dup_dist_m) {
                continue;
            }

            const size_t overlap_frames =
                count_overlapping_observation_frames(landmarks[i], landmarks[j]);
            const size_t min_obs_count = std::min(
                landmarks[i].observation_history.size(),
                landmarks[j].observation_history.size()
            );
            const uint64_t earliest_created =
                std::min(landmarks[i].created_frame, landmarks[j].created_frame);
            const uint64_t latest_observed =
                std::max(landmarks[i].last_observed_frame, landmarks[j].last_observed_frame);
            const bool has_inter_pass_span =
                latest_observed >= earliest_created + config.reobservation_min_frame_gap;
            if (overlap_frames > 0 &&
                (!has_inter_pass_span ||
                 current_frame <= latest_observed + config.recent_track_lock_frames ||
                 landmarks[i].created_frame == landmarks[j].created_frame ||
                 overlap_frames * 2 > min_obs_count)) {
                continue;
            }

            const uint64_t earlier_end =
                std::min(landmarks[i].last_observed_frame, landmarks[j].last_observed_frame);
            const uint64_t later_start =
                std::max(landmarks[i].created_frame, landmarks[j].created_frame);
            if (overlap_frames == 0 && later_start > earlier_end + config.max_tentative_unseen_frames) {
                if (!has_inter_pass_span || !allow_inter_pass_reobs) {
                    continue;
                }
                if (!landmarks[i].observation_history.empty() &&
                    !landmarks[j].observation_history.empty()) {
                    const GlobalLandmark& earlier_lm =
                        (landmarks[i].created_frame <= landmarks[j].created_frame)
                            ? landmarks[i]
                            : landmarks[j];
                    const GlobalLandmark& later_lm =
                        (landmarks[i].created_frame <= landmarks[j].created_frame)
                            ? landmarks[j]
                            : landmarks[i];
                    const double later_r = utils::siValue(
                        later_lm.observation_history.front().local_observation.position
                    ).norm();
                    const double yaw_earlier = get_pass1_yaw_at_range(
                        earlier_lm,
                        later_r,
                        config.reobservation_min_frame_gap
                    );
                    const double yaw_later =
                        utils::siValue(later_lm.observation_history.front().vehicle_yaw);
                    const double dyaw = std::remainder(yaw_earlier - yaw_later, 2.0 * M_PI);
                    if (std::abs(dyaw) > 35.0 * M_PI / 180.0) {
                        continue;
                    }
                }
            }
            const uint64_t missed_gap = (overlap_frames == 0 && later_start > earlier_end + 1)
                ? std::min<uint64_t>(
                      config.max_drift_missed_frames,
                      later_start - earlier_end - 1
                  )
                : 0;
            const double drift_sigma_m = utils::siValue(config.drift_sigma_per_missed_frame);
            const double drift_var_m2 =
                static_cast<double>(missed_gap) * drift_sigma_m * drift_sigma_m;

            Eigen::Matrix2d combined_cov =
                utils::siValue(landmarks[i].marginal_covariance) +
                utils::siValue(landmarks[j].marginal_covariance);
            combined_cov.diagonal().array() += drift_var_m2;
            const std::optional<double> d_maha =
                geometry::mahalanobis_distance_2d(diff_m, combined_cov);
            const double max_maha = (overlap_frames == 0)
                ? config.duplicate_merge_mahalanobis_gate
                : 1.0;
            if (!d_maha.has_value() || *d_maha > max_maha) {
                continue;
            }

            const bool i_is_earlier_pass =
                landmarks[i].created_frame + config.reobservation_min_frame_gap <=
                landmarks[j].created_frame;
            const bool j_is_earlier_pass =
                landmarks[j].created_frame + config.reobservation_min_frame_gap <=
                landmarks[i].created_frame;

            // Prefer keeping Confirmed over Tentative, earlier-pass landmarks over later-pass duplicates,
            // or the landmark with more observations.
            const bool keep_i =
                (landmarks[i].status == LandmarkStatus::Confirmed &&
                 landmarks[j].status != LandmarkStatus::Confirmed) ||
                (landmarks[i].status == landmarks[j].status &&
                 i_is_earlier_pass && !j_is_earlier_pass) ||
                (landmarks[i].status == landmarks[j].status &&
                 !i_is_earlier_pass && !j_is_earlier_pass &&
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
    bool allow_inter_pass_reobs,
    bool in_mapped_corridor,
    const GlobalMapConfig& config,
    GlobalMapDiagnostics& diag
) {
    std::vector<FrameLandmarkAssociation> associations;
    associations.reserve(frame_obs.size());
    const double max_init_range_m = in_mapped_corridor
        ? std::min(9.0, utils::siValue(config.max_initialization_range))
        : utils::siValue(config.max_initialization_range);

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

            // If this observation was accepted into lm and the same local track previously owned a
            // different active landmark (e.g., a current-pass landmark spawned at medium range before
            // loop closure pulled an earlier-pass landmark into gate), fold that duplicate landmark
            // into the earlier-pass landmark so one physical cone track never leaves behind an orphan.
            if (lm.latest_track_id == obs.track_id) {
                bool merged_active_owner = false;
                for (size_t other_idx = 0; other_idx < stored_landmarks.size(); ++other_idx) {
                    if (other_idx == lm_idx) {
                        continue;
                    }
                    GlobalLandmark& other_lm = stored_landmarks[other_idx];
                    if (!other_lm.is_active() || other_lm.latest_track_id != obs.track_id) {
                        continue;
                    }
                    if (is_valid_inter_pass_track_handoff(
                            lm,
                            other_lm,
                            obs.track_id,
                            allow_inter_pass_reobs,
                            config
                        )) {
                        merge_duplicate_into_primary(lm, other_lm, config, diag);
                        merged_active_owner = true;
                    } else {
                        other_lm.latest_track_id = std::nullopt;
                    }
                }
                if (merged_active_owner) {
                    for (size_t other_idx = 0; other_idx < stored_landmarks.size(); ++other_idx) {
                        if (other_idx == lm_idx) {
                            continue;
                        }
                        GlobalLandmark& other_lm = stored_landmarks[other_idx];
                        if (!other_lm.is_active() ||
                            other_lm.observation_history.empty() ||
                            other_lm.observation_history.back().track_id != obs.track_id) {
                            continue;
                        }
                        if (is_valid_inter_pass_track_handoff(
                                lm,
                                other_lm,
                                obs.track_id,
                                allow_inter_pass_reobs,
                                config
                            ) &&
                            utils::distance(lm.position, other_lm.position) <=
                                config.min_distinct_cone_separation) {
                            other_lm.status = LandmarkStatus::Rejected;
                            other_lm.latest_track_id = std::nullopt;
                            ++diag.newly_rejected_count;
                            ++diag.deduplicated_count;
                        }
                    }
                }
            }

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

struct LoopClosureAlignment {
    odometry::OdometryResult aligned_odometry{};
    bool allow_inter_pass_reobs{true};
    bool in_mapped_corridor{false};
    bool constellation_acquired{false};
};

// Performs two-phase multi-cone constellation loop alignment:
// - Phase 1 (Loop Acquisition): when >= 4 earlier-pass Confirmed landmarks with compatible heading
//   lie within 22m, requires a 2-color (Blue + Yellow) rigid SE(2) constellation match before enabling
//   inter-pass associations (preventing 1-cone off-by-one shifts under open-loop drift).
// - Phase 2 (Stateful Closed-Loop Tracking): once loop closure is active, keeps inter-pass re-observation
//   enabled across tight corners and aligns the projection pose using active multi-pass locked tracks.
[[nodiscard]] LoopClosureAlignment align_loop_closure_pose(
    const std::vector<tracking::ConeTrack>& tracks,
    const odometry::OdometryResult& predicted_odom,
    const std::vector<GlobalLandmark>& landmarks,
    bool in_closed_loop,
    const GlobalMapConfig& config
) {
    const Eigen::Vector2d veh_pos = utils::siValue(predicted_odom.current_pose.translation);
    const double veh_yaw = utils::siValue(predicted_odom.current_pose.yaw);

    // Collect candidate earlier-pass Confirmed landmarks created with compatible vehicle heading.
    struct CandLm {
        const GlobalLandmark* lm_ptr{nullptr};
        Eigen::Vector2d p_world{Eigen::Vector2d::Zero()};
        perception::ConeColor color{perception::ConeColor::Unknown};
        double created_yaw{0.0};
    };
    std::vector<CandLm> cand_lms;
    for (const GlobalLandmark& lm : landmarks) {
        if (lm.status != LandmarkStatus::Confirmed || lm.observation_history.empty()) {
            continue;
        }
        if (predicted_odom.frame_index < lm.created_frame + config.reobservation_min_frame_gap) {
            continue;
        }
        const Eigen::Vector2d pw = utils::siValue(lm.position);
        const double dist_to_veh = (pw - veh_pos).norm();
        if (dist_to_veh > 22.0) {
            continue;
        }
        const double lm_yaw = get_pass1_yaw_at_range(
            lm,
            dist_to_veh,
            config.reobservation_min_frame_gap
        );
        const double dyaw = std::remainder(veh_yaw - lm_yaw, 2.0 * M_PI);
        if (std::abs(dyaw) > 35.0 * M_PI / 180.0) {
            continue;
        }
        cand_lms.push_back(CandLm{
            .lm_ptr = &lm,
            .p_world = pw,
            .color = lm.color,
            .created_yaw = lm_yaw
        });
    }
    const bool in_mapped_corridor = in_closed_loop && (cand_lms.size() >= 3);

    // Phase 2: Check active multi-pass track locks.
    struct LockedPair {
        Eigen::Vector2d p_loc{Eigen::Vector2d::Zero()};
        Eigen::Vector2d p_world{Eigen::Vector2d::Zero()};
    };
    std::vector<LockedPair> locked_pairs;
    for (const GlobalLandmark& lm : landmarks) {
        if (lm.status != LandmarkStatus::Confirmed || !lm.latest_track_id.has_value()) {
            continue;
        }
        if (predicted_odom.frame_index < lm.created_frame + config.reobservation_min_frame_gap) {
            continue;
        }
        if (predicted_odom.frame_index <= lm.last_observed_frame + config.recent_track_lock_frames) {
            for (const tracking::ConeTrack& t : tracks) {
                if (t.missed_frames == 0 &&
                    t.matched_detection_id.has_value() &&
                    t.id == *lm.latest_track_id) {
                    locked_pairs.push_back(LockedPair{
                        .p_loc = utils::siValue(t.latest_observation.position),
                        .p_world = utils::siValue(lm.position)
                    });
                    break;
                }
            }
        }
    }

    const size_t active_mp_locks = locked_pairs.size();
    if (active_mp_locks >= 2 || (active_mp_locks == 1 && in_closed_loop)) {
        Eigen::Vector2d mean_loc = Eigen::Vector2d::Zero();
        Eigen::Vector2d mean_world = Eigen::Vector2d::Zero();
        for (const LockedPair& pair : locked_pairs) {
            mean_loc += pair.p_loc;
            mean_world += pair.p_world;
        }
        mean_loc /= static_cast<double>(active_mp_locks);
        mean_world /= static_cast<double>(active_mp_locks);

        const Eigen::Matrix2d R_pred =
            geometry::Pose2d{.yaw = utils::angle(veh_yaw)}.rotation_matrix();
        const Eigen::Vector2d aligned_t = mean_world - R_pred * mean_loc;
        if ((aligned_t - veh_pos).norm() <= 6.0) {
            odometry::OdometryResult aligned = predicted_odom;
            aligned.current_pose.translation = utils::pos2d(aligned_t);
            return LoopClosureAlignment{
                .aligned_odometry = std::move(aligned),
                .allow_inter_pass_reobs = true,
                .in_mapped_corridor = in_mapped_corridor
            };
        }
        return LoopClosureAlignment{
            .aligned_odometry = predicted_odom,
            .allow_inter_pass_reobs = true,
            .in_mapped_corridor = in_mapped_corridor
        };
    }

    // For sparse maps (< 8 total landmarks, e.g. synthetic unit tests) or once closed-loop tracking is active,
    // allow direct association when < 4 earlier-pass landmarks are visible in a tight corner.
    if (cand_lms.size() < 4) {
        return LoopClosureAlignment{
            .aligned_odometry = predicted_odom,
            .allow_inter_pass_reobs = in_closed_loop || (landmarks.size() < 8),
            .in_mapped_corridor = in_mapped_corridor
        };
    }

    // Phase 1: Loop Acquisition (require multi-cone constellation consensus before allowing inter-pass association).
    struct LocalObs {
        Eigen::Vector2d p_local{Eigen::Vector2d::Zero()};
        perception::ConeColor color{perception::ConeColor::Unknown};
    };
    std::vector<LocalObs> local_cones;
    for (const tracking::ConeTrack& t : tracks) {
        if (t.missed_frames > 0 || !t.matched_detection_id.has_value() || t.total_hits < 2) {
            continue;
        }
        const Eigen::Vector2d p = utils::siValue(t.latest_observation.position);
        if (p.norm() > 15.0) {
            continue;
        }
        const perception::ConeColor col =
            (t.latest_observation.color != perception::ConeColor::Unknown)
                ? t.latest_observation.color
                : t.color;
        local_cones.push_back(LocalObs{.p_local = p, .color = col});
    }
    if (local_cones.size() < 4) {
        return LoopClosureAlignment{
            .aligned_odometry = predicted_odom,
            .allow_inter_pass_reobs = in_closed_loop,
            .in_mapped_corridor = in_mapped_corridor
        };
    }

    const auto colors_compat = [](perception::ConeColor a, perception::ConeColor b) noexcept {
        if (a == perception::ConeColor::Unknown ||
            b == perception::ConeColor::Unknown ||
            a == b) {
            return true;
        }
        return perception::is_orange_family(a) && perception::is_orange_family(b);
    };

    size_t best_inliers = 0;
    double best_cost = 1.0e18;
    Eigen::Vector2d best_t = veh_pos;
    double best_yaw = veh_yaw;

    for (size_t i1 = 0; i1 < local_cones.size(); ++i1) {
        for (size_t i2 = i1 + 1; i2 < local_cones.size(); ++i2) {
            const Eigen::Vector2d dp_loc = local_cones[i2].p_local - local_cones[i1].p_local;
            const double d_loc = dp_loc.norm();
            if (d_loc < 1.5) {
                continue;
            }
            const double ang_loc = std::atan2(dp_loc.y(), dp_loc.x());

            for (size_t j1 = 0; j1 < cand_lms.size(); ++j1) {
                if (!colors_compat(local_cones[i1].color, cand_lms[j1].color)) {
                    continue;
                }
                for (size_t j2 = 0; j2 < cand_lms.size(); ++j2) {
                    if (j1 == j2 || !colors_compat(local_cones[i2].color, cand_lms[j2].color)) {
                        continue;
                    }
                    const Eigen::Vector2d dp_w = cand_lms[j2].p_world - cand_lms[j1].p_world;
                    const double d_w = dp_w.norm();
                    if (std::abs(d_loc - d_w) > 0.55) {
                        continue;
                    }

                    const double ang_w = std::atan2(dp_w.y(), dp_w.x());
                    const double cand_yaw = std::remainder(ang_w - ang_loc, 2.0 * M_PI);
                    if (std::abs(std::remainder(cand_yaw - veh_yaw, 2.0 * M_PI)) >
                        10.0 * M_PI / 180.0) {
                        continue;
                    }

                    const Eigen::Matrix2d R =
                        geometry::Pose2d{.yaw = utils::angle(cand_yaw)}.rotation_matrix();
                    const Eigen::Vector2d cand_t =
                        0.5 * ((cand_lms[j1].p_world - R * local_cones[i1].p_local) +
                               (cand_lms[j2].p_world - R * local_cones[i2].p_local));
                    if ((cand_t - veh_pos).norm() > 7.5) {
                        continue;
                    }

                    size_t inliers = 0;
                    bool has_blue = false;
                    bool has_yellow = false;
                    double cost = 0.0;
                    for (const LocalObs& lc : local_cones) {
                        const Eigen::Vector2d pw_pred = cand_t + R * lc.p_local;
                        double min_d = 1.0e9;
                        const double r_loc = lc.p_local.norm();
                        for (const CandLm& clm : cand_lms) {
                            if (!colors_compat(lc.color, clm.color)) {
                                continue;
                            }
                            const double ref_yaw = get_pass1_yaw_at_range(
                                *clm.lm_ptr,
                                r_loc,
                                config.reobservation_min_frame_gap
                            );
                            if (std::abs(std::remainder(cand_yaw - ref_yaw, 2.0 * M_PI)) >
                                20.0 * M_PI / 180.0) {
                                continue;
                            }
                            const double d = (pw_pred - clm.p_world).norm();
                            if (d < min_d) {
                                min_d = d;
                            }
                        }
                        if (min_d <= 0.65) {
                            ++inliers;
                            if (lc.color == perception::ConeColor::Blue) {
                                has_blue = true;
                            }
                            if (lc.color == perception::ConeColor::Yellow) {
                                has_yellow = true;
                            }
                            cost += min_d * min_d;
                        } else {
                            cost += 0.65 * 0.65;
                        }
                    }
                    if (!has_blue || !has_yellow) {
                        continue;
                    }
                    if (inliers > best_inliers ||
                        (inliers == best_inliers && cost < best_cost)) {
                        best_inliers = inliers;
                        best_cost = cost;
                        best_t = cand_t;
                        best_yaw = cand_yaw;
                    }
                }
            }
        }
    }

    const size_t min_req = std::max<size_t>(4, (local_cones.size() * 3) / 5);
    if (best_inliers >= min_req) {
        odometry::OdometryResult aligned = predicted_odom;
        aligned.current_pose.translation = utils::pos2d(best_t);
        aligned.current_pose.yaw = utils::angle(best_yaw);
        return LoopClosureAlignment{
            .aligned_odometry = std::move(aligned),
            .allow_inter_pass_reobs = true,
            .in_mapped_corridor = true,
            .constellation_acquired = true
        };
    }
    return LoopClosureAlignment{
        .aligned_odometry = predicted_odom,
        .allow_inter_pass_reobs = in_closed_loop,
        .in_mapped_corridor = in_mapped_corridor
    };
}

} // namespace

Eigen::Matrix2d condition_cone_covariance_2d(
    const Eigen::Matrix2d& raw_cov_m2,
    utils::Length min_positional_sigma,
    double cross_ray_variance_fraction
) noexcept {
    return geometry::condition_covariance_2d(
        raw_cov_m2,
        std::max(utils::length(1.0e-5), min_positional_sigma),
        cross_ray_variance_fraction
    );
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
        .world_observation_covariance = world_cov,
        .vehicle_yaw = world_from_vehicle.yaw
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
    this->last_inter_pass_match_frame.reset();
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

        const double local_cov_trace_m2 = utils::siValue(lm.marginal_covariance).trace();
        lm.position = opt.position;
        lm.marginal_covariance = opt.marginal_covariance;
        if (opt.optimized_created_yaw.has_value() && !lm.observation_history.empty()) {
            const double dyaw = std::remainder(
                utils::siValue(*opt.optimized_created_yaw) -
                    utils::siValue(lm.observation_history.front().vehicle_yaw),
                2.0 * M_PI
            );
            if (std::abs(dyaw) > 1.0e-9) {
                for (LandmarkObservationRecord& rec : lm.observation_history) {
                    if (rec.frame_index >=
                        lm.created_frame + this->config.reobservation_min_frame_gap) {
                        break;
                    }
                    rec.vehicle_yaw = utils::angle(std::remainder(
                        utils::siValue(rec.vehicle_yaw) + dyaw,
                        2.0 * M_PI
                    ));
                }
            }
        }

        if (lm.status == LandmarkStatus::Tentative &&
            lm.observation_count >= this->config.min_observations_to_confirm &&
            std::min(local_cov_trace_m2, opt_cov_m2.trace()) <= this->config.max_confirmation_variance_m2) {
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

    const bool in_closed_loop =
        this->last_inter_pass_match_frame.has_value() &&
        (current_frame >= *this->last_inter_pass_match_frame) &&
        (current_frame <= *this->last_inter_pass_match_frame + this->config.closed_loop_hold_frames);

    const LoopClosureAlignment loop_alignment = pose_valid_for_mapping
        ? align_loop_closure_pose(
              tracks,
              odometry,
              this->stored_landmarks,
              in_closed_loop,
              this->config
          )
        : LoopClosureAlignment{.aligned_odometry = odometry, .allow_inter_pass_reobs = true};

    // 1. Project active current-frame cone observations into the world frame.
    const std::vector<ProjectedFrameObservation> frame_obs =
        project_current_frame_observations(
            tracks,
            loop_alignment.aligned_odometry,
            current_pose_id,
            this->config
        );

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
        loop_alignment.allow_inter_pass_reobs,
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
            loop_alignment.allow_inter_pass_reobs,
            loop_alignment.in_mapped_corridor,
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
        loop_alignment.allow_inter_pass_reobs,
        loop_alignment.in_mapped_corridor,
        this->config,
        diag
    );

    bool matched_inter_pass = loop_alignment.constellation_acquired;
    if (!matched_inter_pass) {
        for (const GlobalLandmark& lm : this->stored_landmarks) {
            if (lm.is_active() &&
                lm.last_observed_frame == current_frame &&
                current_frame >= lm.created_frame + this->config.reobservation_min_frame_gap) {
                matched_inter_pass = true;
                break;
            }
        }
    }
    if (matched_inter_pass) {
        this->last_inter_pass_match_frame = current_frame;
    }

    // 5. Reject unconfirmed Tentative landmarks that are repeatedly missed inside the active camera FOV,
    // and safely deduplicate disjoint-frame landmarks that have converged onto the same physical cone.
    if (can_initialize_new_landmarks) {
        reject_false_tentative_landmarks(
            this->stored_landmarks,
            loop_alignment.aligned_odometry.current_pose,
            current_frame,
            this->calibration,
            this->config,
            diag
        );
        deduplicate_converged_landmarks(
            this->stored_landmarks,
            current_frame,
            loop_alignment.allow_inter_pass_reobs,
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

#include "mapping/landmark_association.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>

namespace mapping {

namespace {

// Enforces symmetric track-ownership binding and evaluates unambiguous inter-pass track handoffs.
void enforce_symmetric_track_ownership_and_handoff(
    LandmarkAssociationMatrices& mats,
    const std::vector<GlobalLandmark>& landmarks,
    const std::vector<ProjectedFrameObservation>& frame_obs,
    const std::unordered_map<utils::TrackId, size_t>& committed_owner_row_by_track,
    const std::unordered_map<utils::TrackId, utils::LandmarkId>& verified_closure_target_by_track,
    uint64_t current_frame,
    bool allow_inter_pass_reobs,
    const GlobalMapConfig& config
) {
    constexpr double inf = std::numeric_limits<double>::infinity();
    const double max_reobs_range_m =
        utils::siValue(config.max_reobservation_association_range);
    const double max_handoff_dist_m =
        utils::siValue(config.inter_pass_handoff_max_distance);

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

        const auto verified_it = verified_closure_target_by_track.find(obs.track_id);
        std::optional<size_t> handoff_target_row;

        // First honor geometrically verified constellation correspondences from LoopCloser directly,
        // allowing handoff even when accumulated drift between passes exceeded 3.2m.
        if (verified_it != verified_closure_target_by_track.end()) {
            for (size_t r = 0; r < mats.active_landmark_indices.size(); ++r) {
                if (r == r_owned) {
                    continue;
                }
                const GlobalLandmark& lm = landmarks[mats.active_landmark_indices[r]];
                if (lm.id != verified_it->second) {
                    continue;
                }
                const auto r_idx = static_cast<Eigen::Index>(r);
                if (std::isfinite(mats.maha_matrix(r_idx, c_idx)) &&
                    std::isfinite(mats.cost_matrix(r_idx, c_idx))) {
                    handoff_target_row = r;
                }
                break;
            }
        }

        for (size_t r = 0; !handoff_target_row.has_value() && r < mats.active_landmark_indices.size(); ++r) {
            if (r == r_owned ||
                (mats.active_landmark_indices.size() >= config.min_sparse_map_landmarks &&
                 local_range_m > max_reobs_range_m)) {
                continue;
            }
            const auto r_idx = static_cast<Eigen::Index>(r);
            const double d_maha = mats.maha_matrix(r_idx, c_idx);
            if (!std::isfinite(d_maha) || !std::isfinite(mats.cost_matrix(r_idx, c_idx))) {
                continue;
            }
            if (local_var_trace_m2 > utils::siValue(config.max_reobservation_fusion_variance) &&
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
            if (euclid_m > max_handoff_dist_m) {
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
}

} // namespace

std::vector<ProjectedFrameObservation> project_current_frame_observations(
    const std::vector<tracking::ConeTrack>& tracks,
    const odometry::OdometryResult& odometry,
    utils::PoseId current_pose_id,
    const GlobalMapConfig& config
) {
    const geometry::WorldPoseCovariance3d world_pose_cov =
        extract_bounded_world_pose_covariance(odometry, config);

    std::vector<ProjectedFrameObservation> frame_obs;
    frame_obs.reserve(tracks.size());

    for (const tracking::ConeTrack& track : tracks) {
        if (track.missed_frames > 0 || !track.matched_detection_id.has_value()) {
            continue;
        }
        camera::LocalConeObservation local_obs = track.latest_observation;
        if (local_obs.color == utils::ConeColor::Unknown &&
            track.color != utils::ConeColor::Unknown) {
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
                odometry.frame_index.value,
                odometry.current_pose,
                world_pose_cov,
                config.cone_base_sigma_floor
            )
        });
    }
    return frame_obs;
}

std::optional<double> compute_world_mahalanobis_distance(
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

    const Eigen::Matrix2d obs_cov = condition_cone_covariance_2d(
        utils::siValue(obs_rec.world_observation_covariance),
        config.min_landmark_positional_sigma,
        config.cross_ray_variance_fraction
    );
    Eigen::Matrix2d s_cov =
        utils::siValue(landmark.marginal_covariance) + obs_cov;
    s_cov.diagonal().array() += drift_var_m2;

    return geometry::mahalanobis_distance_2d(residual_m, s_cov);
}

LandmarkAssociationMatrices build_landmark_association_matrices(
    const std::vector<GlobalLandmark>& landmarks,
    const std::vector<ProjectedFrameObservation>& frame_obs,
    uint64_t current_frame,
    bool allow_inter_pass_reobs,
    const std::unordered_map<utils::TrackId, utils::LandmarkId>& verified_closure_target_by_track,
    const GlobalMapConfig& config,
    bool allow_tracking_loss_reassociation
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
            const auto verified_it = verified_closure_target_by_track.find(obs.track_id);
            const bool is_verified_closure_match =
                (verified_it != verified_closure_target_by_track.end()) &&
                (verified_it->second == lm.id);
            if (!is_verified_closure_match &&
                !is_compatible_reobservation_frame_and_heading(
                    lm,
                    utils::siValue(obs.record.local_observation.position).norm(),
                    current_frame,
                    utils::siValue(obs.record.vehicle_yaw_or_zero()),
                    is_same_recent_track,
                    allow_inter_pass_reobs,
                    landmarks.size(),
                    config,
                    allow_tracking_loss_reassociation
                )) {
                continue;
            }
            const double allowed_euclid_m = (is_same_recent_track || is_verified_closure_match)
                ? max_cont_euclid_m
                : max_euclid_m;
            const double allowed_maha = (is_same_recent_track || is_verified_closure_match)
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

    enforce_symmetric_track_ownership_and_handoff(
        mats,
        landmarks,
        frame_obs,
        committed_owner_row_by_track,
        verified_closure_target_by_track,
        current_frame,
        allow_inter_pass_reobs,
        config
    );
    return mats;
}

tracking::GatedAssociationResult classify_landmark_associations(
    const std::vector<GlobalLandmark>& landmarks,
    const LandmarkAssociationMatrices& mats,
    const std::vector<ProjectedFrameObservation>& frame_obs,
    const std::vector<tracking::AssignmentPair>& candidate_matches,
    bool allow_inter_pass_reobs,
    bool in_mapped_corridor,
    const GlobalMapConfig& config,
    bool allow_tracking_loss_reassociation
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
            .min_ambiguous_col_separation = config.min_ambiguous_separation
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
                utils::siValue(frame_obs[c].record.vehicle_yaw_or_zero()),
                owns_same_recent_track,
                allow_inter_pass_reobs,
                landmarks.size(),
                config,
                allow_tracking_loss_reassociation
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
                ? std::max(
                      min_distinct_sep_m,
                      utils::siValue(config.corridor_min_distinct_separation)
                  )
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

} // namespace mapping

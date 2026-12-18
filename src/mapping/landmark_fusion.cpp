#include "mapping/landmark_fusion.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>

#include "mapping/landmark_existence.hpp"
#include "utils/robust_math.hpp"

namespace mapping {

namespace {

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
    const utils::Length local_obs_range = utils::norm(obs_rec.local_observation.position);
    const bool is_reobservation_pass =
        (obs_rec.frame_index >= landmark.created_frame + config.reobservation_min_frame_gap);
    const double local_var_trace_m2 =
        utils::siValue(obs_rec.local_observation.covariance).trace();
    const bool is_new_visit =
        (obs_rec.frame_index >=
         landmark.last_observed_frame + config.reobservation_min_frame_gap);
    if (is_reobservation_pass &&
        local_var_trace_m2 > utils::siValue(config.max_reobservation_fusion_variance)) {
        if (mahalanobis_dist <= config.reobservation_continuity_mahalanobis_gate) {
            landmark.latest_track_id = obs_rec.track_id;
            landmark.last_observed_pose_id = obs_rec.pose_id;
            landmark.last_observed_frame = obs_rec.frame_index;
        }
        record_landmark_existence_hit(landmark, local_obs_range, is_new_visit, config);
        return;
    }

    const Eigen::Vector2d prior_pos_m = utils::siValue(landmark.position);
    const Eigen::Vector2d z_w = utils::siValue(obs_rec.world_position);

    const double base_gain = std::clamp(config.repeated_observation_information_gain, 0.02, 1.0);
    const double w_eff = base_gain * utils::huber_weight(
        mahalanobis_dist,
        config.huber_mahalanobis_threshold
    );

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
        condition_cone_covariance_2d(
            raw_meas_cov_m2,
            config.min_landmark_positional_sigma,
            config.cross_ray_variance_fraction
        )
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
        config.color_match.min_color_evidence_weight,
        static_cast<double>(obs_rec.local_observation.confidence)
    );
    const utils::ColorEstimate color_est = utils::accumulate_color_evidence(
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
    record_landmark_existence_hit(landmark, local_obs_range, is_new_visit, config);

    if (meets_landmark_confirmation_criteria(landmark, marginal_cov_m2.trace(), config)) {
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
    const Eigen::Matrix2d conditioned_obs_cov_m2 = condition_cone_covariance_2d(
        utils::siValue(obs_rec.world_observation_covariance),
        config.min_landmark_positional_sigma,
        config.cross_ray_variance_fraction
    );
    const Eigen::Matrix2d initial_info = geometry::invert_2x2_spd(conditioned_obs_cov_m2);
    const Eigen::Matrix2d marginal_cov_m2 = geometry::condition_covariance_2d(
        conditioned_obs_cov_m2,
        config.min_landmark_positional_sigma
    );

    const double color_weight = std::max(
        config.color_match.min_color_evidence_weight,
        static_cast<double>(obs_rec.local_observation.confidence)
    );
    const utils::ColorEstimate color_est = utils::accumulate_color_evidence(
        {0.0, 0.0, 0.0, 0.0},
        utils::ConeColor::Unknown,
        obs_rec.local_observation.color,
        color_weight
    );

    const utils::Length local_obs_range = utils::norm(obs_rec.local_observation.position);
    const double initial_log_odds =
        initial_landmark_existence_log_odds(local_obs_range, config);

    GlobalLandmark lm{
        .id = id,
        .status = LandmarkStatus::Tentative,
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
        .existence_log_odds = initial_log_odds,
        .min_observed_range = local_obs_range,
        .observation_count = 1,
        .current_pass_observations = 1,
        .current_pass_close_observations =
            (local_obs_range <= config.existence.close_corroboration_max_range)
                ? uint32_t{1}
                : uint32_t{0},
        .consecutive_misses = 0
    };
    if (meets_landmark_confirmation_criteria(lm, marginal_cov_m2.trace(), config)) {
        lm.status = LandmarkStatus::Confirmed;
    }
    return lm;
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

    const utils::ColorEstimate merged_color = utils::merge_color_evidence(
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
            if (local_var_trace_m2 > utils::siValue(config.max_reobservation_fusion_variance)) {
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
    merge_landmark_existence_evidence(primary, duplicate, config);
    if (duplicate.created_frame < primary.created_frame) {
        primary.created_frame = duplicate.created_frame;
        primary.created_pose_id = duplicate.created_pose_id;
    }
    if (duplicate.last_observed_frame >= primary.last_observed_frame) {
        primary.last_observed_frame = duplicate.last_observed_frame;
        primary.last_observed_pose_id = duplicate.last_observed_pose_id;
        primary.latest_track_id = duplicate.latest_track_id;
        primary.latest_observation_covariance = duplicate.latest_observation_covariance;
    }

    const double current_var_trace_m2 =
        utils::siValue(primary.marginal_covariance).trace();
    if (meets_landmark_confirmation_criteria(primary, current_var_trace_m2, config)) {
        primary.status = LandmarkStatus::Confirmed;
        if (was_tentative) {
            ++diag.newly_confirmed_count;
        }
    }

    mark_landmark_rejected(duplicate, diag, false);
    ++diag.deduplicated_count;
}

// Folds any current-pass duplicate landmark owned by the same local track into an earlier-pass landmark
// when the track hands off onto the earlier-pass landmark after loop closure.
void resolve_inter_pass_track_handoff_duplicates(
    std::vector<GlobalLandmark>& stored_landmarks,
    size_t primary_lm_idx,
    utils::TrackId track_id,
    bool allow_inter_pass_reobs,
    bool verified_by_loop_closure,
    bool lap_already_completed,
    const GlobalMapConfig& config,
    GlobalMapDiagnostics& diag
) {
    GlobalLandmark& lm = stored_landmarks[primary_lm_idx];
    if (lm.latest_track_id != track_id) {
        return;
    }

    bool merged_active_owner = false;
    for (size_t other_idx = 0; other_idx < stored_landmarks.size(); ++other_idx) {
        if (other_idx == primary_lm_idx) {
            continue;
        }
        GlobalLandmark& other_lm = stored_landmarks[other_idx];
        if (!other_lm.is_active() || other_lm.latest_track_id != track_id) {
            continue;
        }
        if (is_valid_inter_pass_track_handoff(
                lm,
                other_lm,
                track_id,
                allow_inter_pass_reobs,
                config,
                verified_by_loop_closure
            )) {
            if (verified_by_loop_closure && lap_already_completed) {
                // During post-lap relocalization after drift, discard the drifted duplicate
                // without folding drifted pre-relocalization poses into the converged landmark.
                mark_landmark_rejected(other_lm, diag, false);
                ++diag.deduplicated_count;
            } else {
                merge_duplicate_into_primary(lm, other_lm, config, diag);
            }
            merged_active_owner = true;
        } else {
            other_lm.latest_track_id = std::nullopt;
        }
    }

    if (!merged_active_owner) {
        return;
    }

    for (size_t other_idx = 0; other_idx < stored_landmarks.size(); ++other_idx) {
        if (other_idx == primary_lm_idx) {
            continue;
        }
        GlobalLandmark& other_lm = stored_landmarks[other_idx];
        if (!other_lm.is_active() ||
            other_lm.observation_history.empty() ||
            other_lm.observation_history.back().track_id != track_id) {
            continue;
        }
        if (is_valid_inter_pass_track_handoff(
                lm,
                other_lm,
                track_id,
                allow_inter_pass_reobs,
                config
            ) &&
            utils::distance(lm.position, other_lm.position) <=
                config.min_distinct_cone_separation) {
            mark_landmark_rejected(other_lm, diag, false);
            ++diag.deduplicated_count;
        }
    }
}

} // namespace

std::vector<FrameLandmarkAssociation> apply_landmark_associations(
    std::vector<GlobalLandmark>& stored_landmarks,
    uint64_t& next_landmark_id,
    const LandmarkAssociationMatrices& matrices,
    const std::vector<ProjectedFrameObservation>& frame_obs,
    const tracking::GatedAssociationResult& classification,
    bool can_initialize_new_landmarks,
    bool allow_inter_pass_reobs,
    bool in_mapped_corridor,
    bool lap_already_completed,
    const std::unordered_map<utils::TrackId, utils::LandmarkId>& verified_closure_target_by_track,
    const GlobalMapConfig& config,
    GlobalMapDiagnostics& diag
) {
    std::vector<FrameLandmarkAssociation> associations;
    associations.reserve(frame_obs.size());
    const double max_init_range_m = in_mapped_corridor
        ? std::min(
              utils::siValue(config.corridor_max_initialization_range),
              utils::siValue(config.max_initialization_range)
          )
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

            const auto verified_it = verified_closure_target_by_track.find(obs.track_id);
            const bool verified_by_loop_closure =
                (verified_it != verified_closure_target_by_track.end()) &&
                (verified_it->second == lm.id);
            resolve_inter_pass_track_handoff_duplicates(
                stored_landmarks,
                lm_idx,
                obs.track_id,
                allow_inter_pass_reobs,
                verified_by_loop_closure,
                lap_already_completed,
                config,
                diag
            );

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
            local_var_trace_m2 > utils::siValue(config.max_initialization_variance)) {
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
                 static_cast<double>(overlap_frames) >
                     config.dedup_max_frame_overlap_ratio * static_cast<double>(min_obs_count))) {
                continue;
            }

            const uint64_t earlier_end =
                std::min(landmarks[i].last_observed_frame, landmarks[j].last_observed_frame);
            const uint64_t later_start =
                std::max(landmarks[i].created_frame, landmarks[j].created_frame);
            if (overlap_frames == 0 &&
                later_start > earlier_end + config.existence.max_tentative_unseen_frames) {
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
                    const double yaw_earlier = earlier_lm.find_pass1_vehicle_yaw_at_range(
                        later_r,
                        config.reobservation_min_frame_gap
                    );
                    const utils::Angle dyaw = geometry::wrap_angle(
                        utils::angle(yaw_earlier) -
                        later_lm.observation_history.front().vehicle_yaw_or_zero()
                    );
                    if (utils::abs(dyaw) > config.max_inter_pass_heading_diff) {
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
                : config.dedup_overlapping_mahalanobis_gate;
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

} // namespace mapping

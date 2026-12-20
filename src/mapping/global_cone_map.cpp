#include "mapping/global_cone_map.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <utility>

#include "mapping/landmark_association.hpp"
#include "mapping/landmark_fusion.hpp"
#include "tracking/hungarian.hpp"

namespace mapping {

namespace {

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

GlobalConeMap::GlobalConeMap(
    const camera::CameraCalibration& calibration,
    const GlobalMapConfig& config,
    std::optional<perception::RoiMask> roi_mask
)
    : calibration_(calibration),
      config_(config),
      roi_mask_(std::move(roi_mask)) {}

void GlobalConeMap::reset() noexcept {
    this->stored_landmarks.clear();
}

bool GlobalConeMap::is_pose_valid_for_mapping(
    const odometry::OdometryResult& odometry
) const noexcept {
    return this->calibration_.has_observable_metric_scale() &&
           odometry.estimator_state != odometry::EstimatorState::Lost &&
           (odometry.pose_observable ||
            odometry.frame_index.value == 1 ||
            odometry.estimator_state == odometry::EstimatorState::Degraded);
}

void GlobalConeMap::sync_optimized_landmarks(
    std::span<const OptimizedLandmarkEstimate> optimized_landmarks,
    std::span<const odometry::TrajectoryNode> optimized_trajectory
) {
    if (optimized_landmarks.empty() || this->stored_landmarks.empty()) {
        return;
    }

    const bool trajectory_sorted =
        !optimized_trajectory.empty() &&
        std::ranges::is_sorted(
            optimized_trajectory,
            {},
            &odometry::TrajectoryNode::pose_id
        );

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

        const std::optional<utils::Angle> prev_created_yaw =
            !lm.observation_history.empty()
                ? lm.observation_history.front().vehicle_yaw
                : std::nullopt;
        lm.position = opt.position;
        lm.marginal_covariance = opt.marginal_covariance;
        if (!optimized_trajectory.empty()) {
            for (LandmarkObservationRecord& rec : lm.observation_history) {
                if (const geometry::Pose2d* opt_pose =
                        find_trajectory_pose(optimized_trajectory, rec.pose_id, trajectory_sorted)) {
                    rec.vehicle_yaw = opt_pose->yaw;
                    rec.world_position =
                        opt_pose->transform_point(rec.local_observation.position);
                    rec.world_observation_covariance =
                        opt_pose->transform_covariance(rec.local_observation.covariance);
                }
            }
        }

        // Rotate cumulative local measurement Fisher information by any SLAM heading correction
        // on the landmark's creation pose without injecting global open-loop pose uncertainty from T_0.
        if (prev_created_yaw.has_value() &&
            !lm.observation_history.empty() &&
            lm.observation_history.front().vehicle_yaw.has_value()) {
            const utils::Angle created_dyaw = geometry::wrap_angle(
                *lm.observation_history.front().vehicle_yaw - *prev_created_yaw
            );
            if (std::abs(utils::siValue(created_dyaw)) > 1.0e-9) {
                const Eigen::Matrix2d r_delta =
                    geometry::Pose2d{.yaw = created_dyaw}.rotation_matrix();
                const Eigen::Matrix2d rotated_info =
                    (r_delta * lm.local_information * r_delta.transpose()).eval();
                lm.local_information = 0.5 * (rotated_info + rotated_info.transpose());
            }
        }

        const double local_cov_trace_m2 = geometry::condition_covariance_2d(
            geometry::invert_2x2_spd(lm.local_information),
            this->config_.min_landmark_positional_sigma
        ).trace();
        if (meets_landmark_confirmation_criteria(
                lm,
                std::min(local_cov_trace_m2, opt_cov_m2.trace()),
                this->config_
            )) {
            lm.status = LandmarkStatus::Confirmed;
        }
    }
}

GlobalMapAssociationStep GlobalConeMap::associate_and_fuse(
    const std::vector<tracking::ConeTrack>& tracks,
    const MapAlignmentContext& alignment
) {
    const odometry::OdometryResult& aligned_odom = alignment.aligned_odometry;
    const uint64_t current_frame = aligned_odom.frame_index.value;

    GlobalMapAssociationStep step{
        .current_frame = current_frame,
        .aligned_odometry = aligned_odom,
        .allow_inter_pass_reobservation = alignment.allow_inter_pass_reobservation,
        .pose_valid_for_mapping = this->is_pose_valid_for_mapping(aligned_odom),
        .can_initialize_new_landmarks =
            this->calibration_.has_observable_metric_scale() &&
            aligned_odom.estimator_state != odometry::EstimatorState::Lost &&
            (aligned_odom.pose_observable || current_frame == 1)
    };
    step.diagnostics.frame_index = aligned_odom.frame_index;

    const utils::PoseId current_pose_id = aligned_odom.latest_node.has_value()
        ? aligned_odom.latest_node->pose_id
        : utils::PoseId{current_frame};

    // 1. Project active current-frame cone observations into the world frame.
    const std::vector<ProjectedFrameObservation> frame_obs =
        project_current_frame_observations(
            tracks,
            aligned_odom,
            current_pose_id,
            this->config_
        );

    if (!step.pose_valid_for_mapping) {
        step.associations.reserve(frame_obs.size());
        for (const ProjectedFrameObservation& obs : frame_obs) {
            step.associations.push_back(FrameLandmarkAssociation{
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
        return step;
    }

    // 2. Build world-frame association matrices and solve global 1-to-1 bipartite matching.
    std::unordered_map<utils::TrackId, utils::LandmarkId> verified_closure_target_by_track;
    verified_closure_target_by_track.reserve(alignment.verified_track_to_landmark.size());
    for (const auto& [tid, lid] : alignment.verified_track_to_landmark) {
        if (tid.is_valid() && lid.is_valid()) {
            verified_closure_target_by_track.emplace(tid, lid);
        }
    }

    const LandmarkAssociationMatrices matrices = build_landmark_association_matrices(
        this->stored_landmarks,
        frame_obs,
        current_frame,
        alignment.allow_inter_pass_reobservation,
        verified_closure_target_by_track,
        this->config_,
        alignment.allow_tracking_loss_reassociation
    );
    const double max_valid_cost =
        this->config_.continuity_mahalanobis_gate +
        this->config_.color_match.low_confidence_color_mismatch_penalty +
        this->config_.tentative_landmark_cost_bias;
    const std::vector<tracking::AssignmentPair> candidate_matches =
        tracking::solve_hungarian(matrices.cost_matrix, max_valid_cost);

    // 3. Classify candidate matches into unambiguous associations vs. ambiguity rejections.
    const tracking::GatedAssociationResult classification =
        classify_landmark_associations(
            this->stored_landmarks,
            matrices,
            frame_obs,
            candidate_matches,
            alignment.allow_inter_pass_reobservation,
            alignment.in_mapped_corridor,
            this->config_,
            alignment.allow_tracking_loss_reassociation
        );

    // 4. Fuse unambiguous matches and initialize new Tentative landmarks for valid unmatched observations.
    const bool allow_new_landmarks_this_frame =
        step.can_initialize_new_landmarks &&
        (!alignment.lap_completed || alignment.allow_post_lap_new_landmarks);
    step.associations = apply_landmark_associations(
        this->stored_landmarks,
        this->next_landmark_id,
        matrices,
        frame_obs,
        classification,
        allow_new_landmarks_this_frame,
        alignment.allow_inter_pass_reobservation,
        alignment.in_mapped_corridor,
        alignment.lap_completed,
        verified_closure_target_by_track,
        this->config_,
        step.diagnostics
    );

    if (step.can_initialize_new_landmarks) {
        step.exempt_landmark_mask.assign(this->stored_landmarks.size(), uint8_t{0});
        for (size_t r = 0; r < matrices.active_landmark_indices.size(); ++r) {
            if (classification.row_matched_col[r].has_value() ||
                classification.row_ambiguous_maha[r].has_value()) {
                step.exempt_landmark_mask[matrices.active_landmark_indices[r]] = uint8_t{1};
            }
        }

        step.detected_local_cones.reserve(frame_obs.size());
        step.unmatched_local_cones.reserve(frame_obs.size());
        for (size_t c = 0; c < frame_obs.size(); ++c) {
            step.detected_local_cones.push_back(frame_obs[c].record.local_observation);
            if (c >= classification.col_matched_row.size() ||
                !classification.col_matched_row[c].has_value()) {
                step.unmatched_local_cones.push_back(frame_obs[c].record.local_observation);
            }
        }
    }

    return step;
}

GlobalMapResult GlobalConeMap::finalize_frame(
    GlobalMapAssociationStep&& step,
    bool cross_lap_se2_lock_verified
) {
    if (step.pose_valid_for_mapping && step.can_initialize_new_landmarks) {
        // Evaluate 3D projective negative observability and clamped Bayesian existence decay first
        // (so expired/refuted tentative phantoms are rejected before deduplication can fold their noisy
        // estimates into real landmarks), then deduplicate converged disjoint-frame fragments.
        update_negative_landmark_existence(
            this->stored_landmarks,
            LandmarkExistenceFrameContext{
                .current_frame = step.current_frame,
                .aligned_odometry = step.aligned_odometry,
                .cross_lap_se2_lock_verified = cross_lap_se2_lock_verified,
                .calibration = this->calibration_,
                .roi_mask = this->roi_mask_.has_value() ? &(*this->roi_mask_) : nullptr,
                .detected_local_cones = step.detected_local_cones,
                .unmatched_local_cones = step.unmatched_local_cones,
                .exempt_landmark_mask = step.exempt_landmark_mask
            },
            this->config_,
            step.diagnostics
        );

        deduplicate_converged_landmarks(
            this->stored_landmarks,
            step.current_frame,
            step.allow_inter_pass_reobservation,
            this->config_,
            step.diagnostics
        );
    }

    tally_landmark_status_counts(this->stored_landmarks, step.diagnostics);

    return GlobalMapResult{
        .associations = std::move(step.associations),
        .diagnostics = step.diagnostics
    };
}

GlobalMapResult GlobalConeMap::update(
    const std::vector<tracking::ConeTrack>& tracks,
    const odometry::OdometryResult& odometry
) {
    GlobalMapAssociationStep step = this->associate_and_fuse(
        tracks,
        MapAlignmentContext{
            .aligned_odometry = odometry,
            .allow_inter_pass_reobservation = true,
            .in_mapped_corridor = false,
            .lap_completed = false,
            .allow_post_lap_new_landmarks = true
        }
    );
    return this->finalize_frame(std::move(step), false);
}

} // namespace mapping

#include "mapping/landmark_types.hpp"

#include <algorithm>
#include <cmath>

namespace mapping {

namespace {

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

geometry::WorldPoseCovariance3d extract_bounded_world_pose_covariance(
    const odometry::OdometryResult& odometry,
    const GlobalMapConfig& config
) noexcept {
    if (odometry.latest_node.has_value()) {
        // `relative_covariance` is expressed in the previous vehicle frame $v_{k-1}$; rotate using $\psi_{k-1}$.
        const geometry::Pose2d prev_pose =
            odometry.current_pose.compose(odometry.latest_node->relative_motion.inverse());
        return geometry::rotate_pose_covariance_to_world(
            prev_pose,
            geometry::LocalPoseCovariance3d{
                bound_pose_covariance(odometry.latest_node->relative_covariance.matrix, config)
            }
        );
    }
    if (odometry.latest_registration.is_accepted()) {
        const geometry::Pose2d prev_pose =
            odometry.current_pose.compose(odometry.latest_registration.relative_pose.inverse());
        return geometry::rotate_pose_covariance_to_world(
            prev_pose,
            geometry::LocalPoseCovariance3d{
                bound_pose_covariance(odometry.latest_registration.covariance.matrix, config)
            }
        );
    }
    return geometry::WorldPoseCovariance3d{
        bound_pose_covariance(odometry.current_pose_covariance.matrix, config)
    };
}

LandmarkObservationRecord project_observation_to_world(
    const camera::LocalConeObservation& local_obs,
    utils::TrackId track_id,
    utils::PoseId pose_id,
    uint64_t frame_index,
    const geometry::Pose2d& world_from_vehicle,
    const geometry::WorldPoseCovariance3d& world_pose_covariance,
    utils::Length cone_base_sigma_floor
) noexcept {
    const double base_floor_m = utils::siValue(cone_base_sigma_floor);
    Eigen::Matrix2d local_cov_m2 = utils::siValue(local_obs.covariance);
    local_cov_m2.diagonal().array() += base_floor_m * base_floor_m;

    const utils::Position2d world_pos =
        world_from_vehicle.transform_point(local_obs.position);
    const utils::Covariance2d world_cov = geometry::propagate_point_covariance(
        world_from_vehicle,
        world_pose_covariance.matrix,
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

const geometry::Pose2d* find_trajectory_pose(
    std::span<const odometry::TrajectoryNode> optimized_trajectory,
    utils::PoseId pose_id,
    bool is_sorted_by_pose_id
) noexcept {
    if (optimized_trajectory.empty() || !pose_id.is_valid()) {
        return nullptr;
    }
    const uint64_t first_id = optimized_trajectory.front().pose_id.value;
    if (pose_id.value >= first_id) {
        const auto direct_idx = static_cast<size_t>(pose_id.value - first_id);
        if (direct_idx < optimized_trajectory.size() &&
            optimized_trajectory[direct_idx].pose_id == pose_id) {
            return &optimized_trajectory[direct_idx].world_from_vehicle;
        }
    }
    if (is_sorted_by_pose_id) {
        const auto it = std::ranges::lower_bound(
            optimized_trajectory,
            pose_id,
            {},
            &odometry::TrajectoryNode::pose_id
        );
        if (it != optimized_trajectory.end() && it->pose_id == pose_id) {
            return &it->world_from_vehicle;
        }
        return nullptr;
    }
    for (const odometry::TrajectoryNode& node : optimized_trajectory) {
        if (node.pose_id == pose_id) {
            return &node.world_from_vehicle;
        }
    }
    return nullptr;
}

size_t count_overlapping_observation_frames(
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

bool have_overlapping_observation_frames(
    const GlobalLandmark& a,
    const GlobalLandmark& b
) noexcept {
    return count_overlapping_observation_frames(a, b) > 0;
}

bool have_compatible_landmark_colors(
    const GlobalLandmark& a,
    const GlobalLandmark& b
) noexcept {
    return utils::are_cone_colors_compatible(a.color, b.color);
}

std::optional<double> compute_landmark_color_penalty(
    const GlobalLandmark& landmark,
    const camera::LocalConeObservation& obs,
    const GlobalMapConfig& config
) noexcept {
    return utils::compute_color_match_penalty(
        landmark.color,
        landmark.status == LandmarkStatus::Confirmed,
        obs.color,
        obs.confidence,
        config.color_match
    );
}

bool is_compatible_reobservation_frame_and_heading(
    const GlobalLandmark& lm,
    double obs_range_m,
    uint64_t current_frame,
    double current_yaw_rad,
    bool is_same_recent_track,
    bool allow_inter_pass_reobs,
    size_t total_landmarks_count,
    const GlobalMapConfig& config,
    bool allow_tracking_loss_reassociation
) noexcept {
    if (is_same_recent_track) {
        return true;
    }
    if (current_frame <= lm.last_observed_frame + config.existence.max_tentative_unseen_frames) {
        return true;
    }
    if (allow_tracking_loss_reassociation && lm.status == LandmarkStatus::Confirmed) {
        if (!lm.observation_history.empty()) {
            const double ref_yaw = lm.find_pass1_vehicle_yaw_at_range(
                obs_range_m,
                config.reobservation_min_frame_gap
            );
            const utils::Angle dyaw =
                geometry::wrap_angle(utils::angle(current_yaw_rad - ref_yaw));
            if (utils::abs(dyaw) > 2.0 * config.max_inter_pass_heading_diff) {
                return false;
            }
        }
        return true;
    }
    if (!allow_inter_pass_reobs) {
        return false;
    }
    if (total_landmarks_count > 1 &&
        current_frame < lm.created_frame + config.reobservation_min_frame_gap) {
        return false;
    }
    if (total_landmarks_count >= config.min_sparse_map_landmarks &&
        obs_range_m > utils::siValue(config.max_reobservation_association_range)) {
        return false;
    }
    if (!lm.observation_history.empty()) {
        const double ref_yaw = lm.find_pass1_vehicle_yaw_at_range(
            obs_range_m,
            config.reobservation_min_frame_gap
        );
        const utils::Angle dyaw =
            geometry::wrap_angle(utils::angle(current_yaw_rad - ref_yaw));
        if (utils::abs(dyaw) > config.max_reobservation_yaw_difference) {
            return false;
        }
    }
    return true;
}

bool is_valid_inter_pass_track_handoff(
    const GlobalLandmark& earlier_pass_lm,
    const GlobalLandmark& current_pass_lm,
    utils::TrackId track_id,
    bool allow_inter_pass_reobs,
    const GlobalMapConfig& config,
    bool verified_by_loop_closure
) noexcept {
    if (!allow_inter_pass_reobs) {
        return false;
    }
    if (!verified_by_loop_closure &&
        !earlier_pass_lm.observation_history.empty() &&
        !current_pass_lm.observation_history.empty()) {
        const utils::Angle earlier_yaw =
            earlier_pass_lm.observation_history.front().vehicle_yaw_or_zero();
        const utils::Angle current_yaw =
            current_pass_lm.observation_history.front().vehicle_yaw_or_zero();
        const utils::Angle dyaw = geometry::wrap_angle(current_yaw - earlier_yaw);
        if (utils::abs(dyaw) > config.max_inter_pass_heading_diff) {
            return false;
        }
    }
    const bool within_handoff_separation =
        verified_by_loop_closure ||
        (utils::distance(earlier_pass_lm.position, current_pass_lm.position) <=
         config.max_continuity_association_distance);
    return (earlier_pass_lm.status == LandmarkStatus::Confirmed) &&
           (current_pass_lm.created_frame >=
            earlier_pass_lm.created_frame + config.reobservation_min_frame_gap) &&
           !current_pass_lm.observation_history.empty() &&
           (current_pass_lm.observation_history.front().track_id == track_id) &&
           (current_pass_lm.observation_history.back().track_id == track_id) &&
           within_handoff_separation &&
           have_compatible_landmark_colors(earlier_pass_lm, current_pass_lm) &&
           !have_overlapping_observation_frames(earlier_pass_lm, current_pass_lm);
}

} // namespace mapping

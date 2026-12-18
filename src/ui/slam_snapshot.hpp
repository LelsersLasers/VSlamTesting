#pragma once

#include <algorithm>
#include <cstdint>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "estimator/slam_backend.hpp"
#include "geometry/frames.hpp"
#include "mapping/global_cone_map.hpp"
#include "odometry/monocular_odometry.hpp"
#include "perception/cone_detector.hpp"
#include "planning/track_reconstructor.hpp"
#include "tracking/cone_tracker.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace ui {

// Active cone track projected into the world frame $\mathcal{F}_w$ using the current vehicle pose.
struct WorldProjectedCone {
    utils::TrackId track_id{};
    tracking::TrackState state{tracking::TrackState::Tentative};
    perception::ConeColor color{perception::ConeColor::Unknown};
    utils::Position2d world_position{utils::pos2d(0.0, 0.0)};
    utils::Covariance2d world_covariance{utils::cov2d(Eigen::Matrix2d::Identity())};
    bool is_registration_inlier{false};
};

// Lightweight, heap-free trajectory node published to the UI render thread so historical poses
// retroactively update whenever the factor-graph SLAM backend reoptimizes the trajectory.
struct UiTrajectoryNode {
    utils::PoseId pose_id{};
    uint64_t frame_index{0};
    geometry::Pose2d world_from_vehicle{geometry::Pose2d::identity()};
    utils::Speed smoothed_speed{utils::speed(0.0)};
    bool pose_observable{false};
};

// Lightweight, heap-free landmark display state published to the UI render thread without copying observation histories.
struct UiLandmark {
    utils::LandmarkId id{};
    mapping::LandmarkStatus status{mapping::LandmarkStatus::Tentative};
    perception::ConeColor color{perception::ConeColor::Unknown};
    utils::Position2d position{utils::pos2d(0.0, 0.0)};
    utils::Covariance2d marginal_covariance{utils::cov2d(Eigen::Matrix2d::Identity())};
    utils::Covariance2d latest_observation_covariance{utils::cov2d(Eigen::Matrix2d::Identity())};
    uint64_t last_observed_frame{0};
    uint32_t observation_count{0};

    [[nodiscard]] constexpr bool is_active() const noexcept {
        return this->status != mapping::LandmarkStatus::Rejected;
    }

    [[nodiscard]] constexpr bool is_observed_in_frame(uint64_t frame_index) const noexcept {
        return this->is_active() && this->last_observed_frame == frame_index;
    }
};

// Immutable, versioned snapshot of factor-graph SLAM optimization, monocular pose estimation,
// and persistent global map state published to the UI render thread independently of VisionSnapshot.
struct SlamSnapshot {
    uint64_t sequence{0};
    uint64_t frame_index{0};
    double compute_ms{0.0};

    odometry::OdometryResult odometry{};
    std::vector<UiTrajectoryNode> optimized_trajectory{};
    std::vector<utils::Position2d> raw_odometry_positions{};
    std::vector<WorldProjectedCone> current_world_cones{};
    std::vector<UiLandmark> landmarks{};
    mapping::GlobalMapDiagnostics map_diagnostics{};
    estimator::SlamOptimizationDiagnostics slam_diagnostics{};
    loop_closure::LoopClosureResult loop_closure{};
    std::shared_ptr<const estimator::LoopClosureCorrectionSnapshot> closure_correction{
        estimator::empty_closure_correction_snapshot()
    };
    planning::TrackReconstructionResult track_reconstruction{};
};

// Converts full TrajectoryNode records into lightweight UiTrajectoryNode entries for dashboard rendering.
[[nodiscard]] inline std::vector<UiTrajectoryNode> build_ui_trajectory_nodes(
    const std::vector<odometry::TrajectoryNode>& nodes
) {
    std::vector<UiTrajectoryNode> out;
    out.reserve(nodes.size());
    for (const odometry::TrajectoryNode& node : nodes) {
        out.push_back(UiTrajectoryNode{
            .pose_id = node.pose_id,
            .frame_index = node.frame_index.value,
            .world_from_vehicle = node.world_from_vehicle,
            .smoothed_speed = node.smoothed_speed,
            .pose_observable = node.pose_observable
        });
    }
    return out;
}

// Projects current vehicle-frame tracks into the world frame $\mathcal{F}_w$ and packages an immutable SlamSnapshot
// combining factor-graph optimized poses, optimized landmark positions + marginal covariances, and raw odometry reference points.
[[nodiscard]] inline SlamSnapshot build_slam_snapshot(
    uint64_t frame_index,
    double compute_ms,
    const odometry::OdometryResult& odom_res,
    const std::vector<tracking::ConeTrack>& tracks,
    std::span<const mapping::GlobalLandmark> landmarks = {},
    const mapping::GlobalMapResult& map_res = {},
    const loop_closure::LoopClosureResult& loop_res = {},
    const estimator::SlamBackendResult& slam_res = {},
    const std::vector<odometry::TrajectoryNode>& raw_trajectory = {},
    planning::TrackReconstructionResult track_reconstruction = {},
    uint32_t max_coasting_frames = 2
) {
    odometry::OdometryResult published_odom = odom_res;
    if (!slam_res.optimized_trajectory.empty()) {
        const odometry::TrajectoryNode& latest_opt_node =
            slam_res.optimized_trajectory.back();
        published_odom.current_pose = slam_res.current_pose;
        published_odom.current_pose_covariance = slam_res.current_pose_covariance;
        if (published_odom.smoothed_speed.has_value()) {
            published_odom.smoothed_speed = latest_opt_node.smoothed_speed;
        }
        if (published_odom.smoothed_yaw_rate.has_value()) {
            published_odom.smoothed_yaw_rate = latest_opt_node.smoothed_yaw_rate;
        }
        if (published_odom.latest_node.has_value()) {
            published_odom.latest_node->world_from_vehicle = slam_res.current_pose;
            published_odom.latest_node->pose_covariance = slam_res.current_pose_covariance;
            published_odom.latest_node->instantaneous_speed =
                latest_opt_node.instantaneous_speed;
            published_odom.latest_node->smoothed_speed =
                latest_opt_node.smoothed_speed;
            published_odom.latest_node->instantaneous_yaw_rate =
                latest_opt_node.instantaneous_yaw_rate;
            published_odom.latest_node->smoothed_yaw_rate =
                latest_opt_node.smoothed_yaw_rate;
        }
    }

    std::vector<UiTrajectoryNode> ui_trajectory = !slam_res.optimized_trajectory.empty()
        ? build_ui_trajectory_nodes(slam_res.optimized_trajectory)
        : build_ui_trajectory_nodes(raw_trajectory);
    if (ui_trajectory.empty() && published_odom.latest_node.has_value()) {
        ui_trajectory = build_ui_trajectory_nodes({*published_odom.latest_node});
    }

    std::vector<utils::Position2d> raw_positions;
    raw_positions.reserve(raw_trajectory.size());
    for (const odometry::TrajectoryNode& raw_node : raw_trajectory) {
        raw_positions.push_back(raw_node.world_from_vehicle.translation);
    }

    const std::unordered_set<utils::TrackId> inlier_ids(
        published_odom.latest_registration.inlier_track_ids.begin(),
        published_odom.latest_registration.inlier_track_ids.end()
    );

    const geometry::Pose2d& w_from_v = published_odom.current_pose;
    const geometry::WorldPoseCovariance3d world_step_pose_cov =
        published_odom.latest_node.has_value()
            ? geometry::rotate_pose_covariance_to_world(
                  w_from_v,
                  published_odom.latest_node->relative_covariance
              )
            : (published_odom.latest_registration.is_accepted()
                   ? geometry::rotate_pose_covariance_to_world(
                         w_from_v,
                         published_odom.latest_registration.covariance
                     )
                   : geometry::WorldPoseCovariance3d::zero());

    std::vector<WorldProjectedCone> world_cones;
    world_cones.reserve(tracks.size());

    for (const tracking::ConeTrack& track : tracks) {
        if (track.missed_frames > max_coasting_frames) {
            continue;
        }

        const utils::Position2d world_pos = w_from_v.transform_point(track.position);
        const utils::Covariance2d total_world_cov = geometry::propagate_point_covariance(
            w_from_v,
            world_step_pose_cov,
            track.position,
            track.position_covariance()
        );

        world_cones.push_back(WorldProjectedCone{
            .track_id = track.id,
            .state = track.state,
            .color = track.color,
            .world_position = world_pos,
            .world_covariance = total_world_cov,
            .is_registration_inlier = inlier_ids.contains(track.id)
        });
    }

    const bool opt_lms_sorted = std::ranges::is_sorted(
        slam_res.optimized_landmarks,
        {},
        &mapping::OptimizedLandmarkEstimate::id
    );

    std::vector<UiLandmark> ui_landmarks;
    ui_landmarks.reserve(landmarks.size());
    for (const mapping::GlobalLandmark& lm : landmarks) {
        utils::Position2d lm_pos = lm.position;
        utils::Covariance2d lm_marginal_cov = lm.marginal_covariance;
        if (!slam_res.optimized_landmarks.empty()) {
            const mapping::OptimizedLandmarkEstimate* matched_opt = nullptr;
            if (opt_lms_sorted) {
                const auto it = std::ranges::lower_bound(
                    slam_res.optimized_landmarks,
                    lm.id,
                    {},
                    &mapping::OptimizedLandmarkEstimate::id
                );
                if (it != slam_res.optimized_landmarks.end() && it->id == lm.id) {
                    matched_opt = &(*it);
                }
            } else {
                const auto it = std::ranges::find_if(
                    slam_res.optimized_landmarks,
                    [&](const mapping::OptimizedLandmarkEstimate& est) {
                        return est.id == lm.id;
                    }
                );
                if (it != slam_res.optimized_landmarks.end()) {
                    matched_opt = &(*it);
                }
            }
            if (matched_opt != nullptr) {
                lm_pos = matched_opt->position;
                lm_marginal_cov = matched_opt->marginal_covariance;
            }
        }

        ui_landmarks.push_back(UiLandmark{
            .id = lm.id,
            .status = lm.status,
            .color = lm.color,
            .position = lm_pos,
            .marginal_covariance = lm_marginal_cov,
            .latest_observation_covariance = lm.latest_observation_covariance,
            .last_observed_frame = lm.last_observed_frame,
            .observation_count = lm.observation_count
        });
    }

    return SlamSnapshot{
        .sequence = 0,
        .frame_index = frame_index,
        .compute_ms = compute_ms,
        .odometry = std::move(published_odom),
        .optimized_trajectory = std::move(ui_trajectory),
        .raw_odometry_positions = std::move(raw_positions),
        .current_world_cones = std::move(world_cones),
        .landmarks = std::move(ui_landmarks),
        .map_diagnostics = map_res.diagnostics,
        .slam_diagnostics = slam_res.diagnostics,
        .loop_closure = loop_res,
        .closure_correction = slam_res.closure_correction
            ? slam_res.closure_correction
            : estimator::empty_closure_correction_snapshot(),
        .track_reconstruction = std::move(track_reconstruction)
    };
}

} // namespace ui

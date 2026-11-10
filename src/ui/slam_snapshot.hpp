#pragma once

#include <cstdint>
#include <unordered_set>
#include <vector>

#include <Eigen/Core>

#include "geometry/frames.hpp"
#include "mapping/global_cone_map.hpp"
#include "odometry/monocular_odometry.hpp"
#include "perception/cone_detector.hpp"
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

// Immutable, versioned snapshot of monocular pose estimation and persistent global map state
// published to the UI render thread independently of VisionSnapshot.
struct SlamSnapshot {
    uint64_t sequence{0};
    uint64_t frame_index{0};
    double compute_ms{0.0};

    odometry::OdometryResult odometry{};
    std::vector<WorldProjectedCone> current_world_cones{};
    std::vector<mapping::GlobalLandmark> landmarks{};
    std::vector<mapping::FrameLandmarkAssociation> landmark_associations{};
    mapping::GlobalMapDiagnostics map_diagnostics{};
    utils::Position2d map_min{utils::pos2d(0.0, 0.0)};
    utils::Position2d map_max{utils::pos2d(0.0, 0.0)};
};

// Projects current vehicle-frame tracks into the world frame $\mathcal{F}_w$ with propagated pose + observation covariance,
// and packages an immutable SlamSnapshot (including persistent global landmarks) for the UI.
[[nodiscard]] inline SlamSnapshot build_slam_snapshot(
    uint64_t frame_index,
    double compute_ms,
    const odometry::OdometryResult& odom_res,
    const std::vector<tracking::ConeTrack>& tracks,
    const mapping::GlobalMapResult& map_res = {}
) {
    std::unordered_set<utils::TrackId> inlier_ids(
        odom_res.latest_registration.inlier_track_ids.begin(),
        odom_res.latest_registration.inlier_track_ids.end()
    );

    const geometry::Pose2d& w_from_v = odom_res.current_pose;
    const Eigen::Matrix3d step_pose_cov = odom_res.latest_registration.is_accepted()
        ? odom_res.latest_registration.covariance
        : Eigen::Matrix3d::Zero();

    std::vector<WorldProjectedCone> world_cones;
    world_cones.reserve(tracks.size());

    for (const tracking::ConeTrack& track : tracks) {
        if (track.missed_frames > 2) {
            continue;
        }

        const utils::Position2d world_pos = w_from_v.transform_point(track.position);
        const utils::Covariance2d total_world_cov = geometry::propagate_point_covariance(
            w_from_v,
            step_pose_cov,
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

    return SlamSnapshot{
        .sequence = 0,
        .frame_index = frame_index,
        .compute_ms = compute_ms,
        .odometry = odom_res,
        .current_world_cones = std::move(world_cones),
        .landmarks = map_res.landmarks,
        .landmark_associations = map_res.associations,
        .map_diagnostics = map_res.diagnostics,
        .map_min = map_res.map_min,
        .map_max = map_res.map_max
    };
}

} // namespace ui

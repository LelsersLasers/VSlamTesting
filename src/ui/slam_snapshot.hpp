#pragma once

#include <cstdint>
#include <unordered_set>
#include <vector>

#include <Eigen/Core>

#include "geometry/frames.hpp"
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

// Immutable, versioned snapshot of monocular pose estimation and trajectory state
// published to the UI render thread independently of VisionSnapshot.
struct SlamSnapshot {
    uint64_t sequence{0};
    uint64_t frame_index{0};
    double compute_ms{0.0};

    odometry::OdometryResult odometry{};
    std::vector<odometry::TrajectoryNode> trajectory{};
    std::vector<WorldProjectedCone> current_world_cones{};
};

// Projects current vehicle-frame tracks into the world frame $\mathcal{F}_w$ with propagated pose + observation covariance,
// and packages an immutable SlamSnapshot for the UI.
[[nodiscard]] inline SlamSnapshot build_slam_snapshot(
    uint64_t frame_index,
    double compute_ms,
    const odometry::OdometryResult& odom_res,
    std::vector<odometry::TrajectoryNode> trajectory,
    const std::vector<tracking::ConeTrack>& tracks
) {
    std::unordered_set<utils::TrackId> inlier_ids(
        odom_res.latest_registration.inlier_track_ids.begin(),
        odom_res.latest_registration.inlier_track_ids.end()
    );

    const geometry::Pose2d& w_from_v = odom_res.current_pose;
    const double psi = utils::siValue(w_from_v.yaw);
    const double c = std::cos(psi);
    const double s = std::sin(psi);

    std::vector<WorldProjectedCone> world_cones;
    world_cones.reserve(tracks.size());

    for (const tracking::ConeTrack& track : tracks) {
        if (track.missed_frames > 2) {
            continue;
        }

        const utils::Position2d world_pos = w_from_v.transform_point(track.position);
        const Eigen::Matrix2d obs_world_cov =
            utils::siValue(w_from_v.transform_covariance(track.position_covariance()));

        // Propagate current relative-pose uncertainty into the cone's world position covariance
        // without double-counting the full-lap accumulated trajectory covariance (already shown on the vehicle pose):
        // $$ J_{\text{pose}} = \begin{bmatrix} 1 & 0 & -x_v \sin\psi - y_v \cos\psi \\ 0 & 1 & x_v \cos\psi - y_v \sin\psi \end{bmatrix} $$
        const Eigen::Vector2d p_v = utils::siValue(track.position);
        Eigen::Matrix<double, 2, 3> j_pose;
        j_pose << 1.0, 0.0, -p_v.x() * s - p_v.y() * c,
                  0.0, 1.0,  p_v.x() * c - p_v.y() * s;

        const Eigen::Matrix3d step_pose_cov = odom_res.latest_registration.is_accepted()
            ? odom_res.latest_registration.covariance
            : Eigen::Matrix3d::Zero();
        const Eigen::Matrix2d total_world_cov = (
            obs_world_cov +
            j_pose * step_pose_cov * j_pose.transpose()
        ).eval();

        world_cones.push_back(WorldProjectedCone{
            .track_id = track.id,
            .state = track.state,
            .color = track.color,
            .world_position = world_pos,
            .world_covariance = utils::cov2d(total_world_cov),
            .is_registration_inlier = inlier_ids.contains(track.id)
        });
    }

    return SlamSnapshot{
        .sequence = 0,
        .frame_index = frame_index,
        .compute_ms = compute_ms,
        .odometry = odom_res,
        .trajectory = std::move(trajectory),
        .current_world_cones = std::move(world_cones)
    };
}

} // namespace ui

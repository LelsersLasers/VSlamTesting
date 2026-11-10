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
};

// Immutable, versioned snapshot of monocular pose estimation and persistent global map state
// published to the UI render thread independently of VisionSnapshot.
struct SlamSnapshot {
    uint64_t sequence{0};
    uint64_t frame_index{0};
    double compute_ms{0.0};

    odometry::OdometryResult odometry{};
    std::vector<WorldProjectedCone> current_world_cones{};
    std::vector<UiLandmark> landmarks{};
    mapping::GlobalMapDiagnostics map_diagnostics{};
};

// Projects current vehicle-frame tracks into the world frame $\mathcal{F}_w$ with propagated pose + observation covariance,
// and packages an immutable SlamSnapshot (with lightweight UiLandmark summaries) for the UI.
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
    const Eigen::Matrix3d world_step_pose_cov = odom_res.latest_registration.is_accepted()
        ? geometry::rotate_pose_covariance_to_world(
              w_from_v,
              odom_res.latest_registration.covariance
          )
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

    std::vector<UiLandmark> ui_landmarks;
    ui_landmarks.reserve(map_res.landmarks.size());
    for (const mapping::GlobalLandmark& lm : map_res.landmarks) {
        ui_landmarks.push_back(UiLandmark{
            .id = lm.id,
            .status = lm.status,
            .color = lm.color,
            .position = lm.position,
            .marginal_covariance = lm.marginal_covariance,
            .latest_observation_covariance = lm.latest_observation_covariance,
            .last_observed_frame = lm.last_observed_frame,
            .observation_count = lm.observation_count
        });
    }

    return SlamSnapshot{
        .sequence = 0,
        .frame_index = frame_index,
        .compute_ms = compute_ms,
        .odometry = odom_res,
        .current_world_cones = std::move(world_cones),
        .landmarks = std::move(ui_landmarks),
        .map_diagnostics = map_res.diagnostics
    };
}

} // namespace ui

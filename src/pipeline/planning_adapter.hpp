#pragma once

#include <optional>
#include <span>
#include <vector>

#include "geometry/frames.hpp"
#include "loop_closure/loop_closure_types.hpp"
#include "mapping/landmark_types.hpp"
#include "odometry/monocular_odometry.hpp"
#include "planning/track_inputs.hpp"
#include "planning/track_reconstructor.hpp"
#include "tracking/cone_tracker.hpp"

namespace pipeline {

// Adapts persistent global landmarks into pure PlanningCone records (including close-range pre-abeam lateral offsets).
[[nodiscard]] std::vector<planning::PlanningCone> adapt_landmarks_to_planning_cones(
    std::span<const mapping::GlobalLandmark> landmarks,
    const planning::TrackReconstructorConfig& config = {}
);

// Adapts full odometry TrajectoryNodes into minimal planning TrajectoryPoses.
[[nodiscard]] std::vector<planning::TrajectoryPose> adapt_trajectory_to_planning_poses(
    std::span<const odometry::TrajectoryNode> trajectory
);

// Builds a self-contained TrackReconstructionInput from global landmarks, trajectory, loop-closure status,
// and optional active local cone tracks (performing open-track local lookahead projection and deduplication).
[[nodiscard]] planning::TrackReconstructionInput build_planning_input(
    std::span<const mapping::GlobalLandmark> landmarks,
    std::span<const odometry::TrajectoryNode> trajectory = {},
    const loop_closure::LoopClosureResult& loop_closure = {},
    std::span<const tracking::ConeTrack> local_tracks = {},
    const std::optional<geometry::Pose2d>& current_pose = std::nullopt,
    const planning::TrackReconstructorConfig& config = {}
);

} // namespace pipeline

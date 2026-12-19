#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include <Eigen/Core>

#include "geometry/frames.hpp"
#include "planning/delaunay.hpp"
#include "planning/track_inputs.hpp"
#include "planning/track_reconstructor.hpp"

namespace planning::detail {

// Single-lap prefix of the vehicle trajectory poses and their corresponding video frame indices.
struct SingleLapTrajectory {
    std::vector<geometry::Pose2d> poses{};
    std::vector<uint64_t> frames{};
};

// Extracts the single-lap prefix of the vehicle trajectory (stopping at first_lap_completion_frame
// or when the trajectory returns to the start zone after a full-lap excursion).
[[nodiscard]] SingleLapTrajectory extract_single_lap_trajectory_poses(
    std::span<const TrajectoryPose> trajectory,
    const LapContext& lap,
    const TrackReconstructorConfig& config
);

// Generates and scores candidate centerline paths from plausible cross-track edges using multi-seed beam search
// and trajectory-guided corridor ordering.
[[nodiscard]] std::vector<CenterlineCandidate> generate_centerline_candidates(
    const DelaunayMesh& mesh,
    std::span<const CrossTrackEdge> gates,
    std::span<const BoundaryCone> cones,
    std::span<const Eigen::Vector2d> cone_coords_m,
    std::span<const geometry::Pose2d> single_lap_poses,
    std::span<const uint64_t> single_lap_frames,
    bool slam_lap_completed,
    const TrackReconstructorConfig& config
);

} // namespace planning::detail

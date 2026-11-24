#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <Eigen/Core>

#include "planning/track_reconstructor.hpp"

namespace planning::detail {

// Single-lap prefix of the vehicle trajectory poses and their corresponding video frame indices.
struct SingleLapTrajectory {
    std::vector<geometry::Pose2d> poses{};
    std::vector<uint64_t> frames{};
};

// Returns true if raw_color is a lateral boundary color (Blue or Yellow) that conflicts with side.
[[nodiscard]] constexpr bool does_raw_color_conflict_with_side(
    perception::ConeColor raw_color,
    BoundarySide side
) noexcept {
    if (side == BoundarySide::Left && raw_color == perception::ConeColor::Yellow) {
        return true;
    }
    if (side == BoundarySide::Right && raw_color == perception::ConeColor::Blue) {
        return true;
    }
    return false;
}

// Estimates the nominal track width from high-confidence Blue-Yellow Delaunay edges.
[[nodiscard]] utils::Length estimate_nominal_track_width(
    const DelaunayMesh& mesh,
    std::span<const BoundaryCone> cones,
    const TrackReconstructorConfig& config
);

// Extracts all Delaunay edges within [min_track_width, max_track_width] as candidate cross-track gates.
[[nodiscard]] std::vector<CrossTrackEdge> extract_plausible_cross_track_edges(
    const DelaunayMesh& mesh,
    std::span<const BoundaryCone> cones,
    utils::Length nominal_width,
    bool slam_lap_completed,
    const TrackReconstructorConfig& config
);

// Extracts the single-lap prefix of the vehicle trajectory (stopping at first_lap_completion_frame
// or when the trajectory returns to the start zone after a full-lap excursion).
[[nodiscard]] SingleLapTrajectory extract_single_lap_trajectory_poses(
    std::span<const odometry::TrajectoryNode> trajectory,
    const loop_closure::LoopClosureResult& loop_closure,
    const TrackReconstructorConfig& config
);

// Generates and scores candidate centerline paths from plausible cross-track edges using multi-seed beam search.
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

// Bridges missing-cone gaps and single-rail sections by inserting virtual centerline waypoints.
[[nodiscard]] size_t insert_virtual_bridges_for_unmatched_cones(
    std::vector<CenterlineWaypoint>& waypoints,
    std::span<const BoundaryCone> cones,
    std::span<const geometry::Pose2d> single_lap_poses,
    utils::Length nominal_width,
    bool is_closed_loop,
    const TrackReconstructorConfig& config
);

// Relaxes staggered gate midpoints with gate-bounded Laplacian smoothing and filters closely spaced knots.
[[nodiscard]] std::vector<CenterlineWaypoint> smooth_and_downsample_waypoints(
    std::vector<CenterlineWaypoint> waypoints,
    bool is_closed_loop,
    const TrackReconstructorConfig& config
);

// Output of Frenet-coupled boundary spline fitting, rail ordering, and Huber-IRLS outlier rejection.
struct BoundaryCorridorFitResult {
    TrackBoundaryCorridor corridor{};
    std::vector<BoundaryCone> left_boundary{};
    std::vector<BoundaryCone> right_boundary{};
    std::vector<BoundaryCone> outlier_cones{};
};

// Projects boundary cones onto the fitted centerline spline, resolves unknown cone sides,
// fits Huber-IRLS 1D smoothing half-width splines for the left and right rails, flags outliers,
// and samples smooth $C^2$ left/right boundary curves with gap-bridging support metadata.
[[nodiscard]] BoundaryCorridorFitResult fit_boundary_corridor(
    std::span<BoundaryCone> boundary_cones,
    std::span<const CenterlineWaypoint> selected_waypoints,
    const CubicSpline2d& centerline_spline,
    utils::Length nominal_width,
    const TrackReconstructorConfig& config
);

} // namespace planning::detail

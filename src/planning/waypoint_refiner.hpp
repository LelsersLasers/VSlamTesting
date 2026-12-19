#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "geometry/frames.hpp"
#include "planning/track_reconstructor.hpp"
#include "utils/quantities.hpp"

namespace planning::detail {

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

} // namespace planning::detail

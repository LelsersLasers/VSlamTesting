#pragma once

#include <span>
#include <vector>

#include "planning/boundary_corridor.hpp"
#include "planning/cubic_spline.hpp"
#include "planning/track_reconstructor.hpp"
#include "utils/quantities.hpp"

namespace planning::detail {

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

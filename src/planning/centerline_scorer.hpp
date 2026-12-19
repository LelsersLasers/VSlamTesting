#pragma once

#include <cstddef>
#include <span>

#include <Eigen/Core>

#include "planning/cross_track_gates.hpp"
#include "planning/track_reconstructor.hpp"

namespace planning::detail {

// Evaluates the 4-component CenterlineScoreBreakdown for an ordered sequence of OrientedGates.
[[nodiscard]] CenterlineScoreBreakdown score_oriented_gate_sequence(
    std::span<const size_t> og_indices,
    std::span<const OrientedGate> oriented_gates,
    std::span<const Eigen::Vector2d> cone_coords_m,
    bool is_closed,
    const TrackReconstructorConfig& config
) noexcept;

// Converts a sequence of OrientedGate indices into a CenterlineCandidate with waypoints and arc length.
[[nodiscard]] CenterlineCandidate build_candidate_from_oriented_gates(
    std::span<const size_t> og_indices,
    std::span<const OrientedGate> oriented_gates,
    std::span<const CrossTrackEdge> gates,
    std::span<const Eigen::Vector2d> cone_coords_m,
    bool is_closed_loop,
    const TrackReconstructorConfig& config
);

// Checks whether an ordered sequence of OrientedGates forms a verified closed loop.
[[nodiscard]] bool verify_closed_loop_gate_sequence(
    std::span<const size_t> og_indices,
    std::span<const OrientedGate> oriented_gates,
    bool slam_lap_completed,
    bool has_trajectory,
    const TrackReconstructorConfig& config
) noexcept;

} // namespace planning::detail

#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include <Eigen/Core>

#include "planning/delaunay.hpp"
#include "planning/track_reconstructor.hpp"
#include "utils/quantities.hpp"

namespace planning::detail {

// Directed cross-track gate node corresponding to a CrossTrackEdge traversed with a chosen left/right orientation.
struct OrientedGate {
    size_t gate_idx{0};
    size_t left_cone{0};
    size_t right_cone{0};
    Eigen::Vector2d midpoint_m{Eigen::Vector2d::Zero()};
    Eigen::Vector2d forward_normal{Eigen::Vector2d::UnitX()};
    double width_m{3.5};
    double width_score{1.0};
    double color_score{0.5};
};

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

// Expands undirected CrossTrackEdges into 2 directed OrientedGates per gate.
[[nodiscard]] std::vector<OrientedGate> build_oriented_gates(
    std::span<const CrossTrackEdge> gates
);

// Precomputes top-K forward transitions between OrientedGates using O(G) triangle-indexed Delaunay adjacency.
[[nodiscard]] std::vector<std::vector<size_t>> build_gate_transition_graph(
    const DelaunayMesh& mesh,
    std::span<const CrossTrackEdge> gates,
    std::span<const OrientedGate> oriented_gates,
    std::span<const Eigen::Vector2d> cone_coords_m,
    const TrackReconstructorConfig& config
);

} // namespace planning::detail

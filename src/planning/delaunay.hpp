#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <vector>

#include "utils/quantities.hpp"

namespace planning {

// Single counter-clockwise triangle in a 2D Delaunay triangulation.
struct DelaunayTriangle {
    std::array<size_t, 3> vertices{0, 0, 0};
    utils::Position2d circumcenter{utils::pos2d(0.0, 0.0)};
    utils::Length circumradius{utils::length(0.0)};

    [[nodiscard]] constexpr bool contains_vertex(size_t v) const noexcept {
        return this->vertices[0] == v ||
               this->vertices[1] == v ||
               this->vertices[2] == v;
    }
};

// Unique undirected edge $(u, v)$ with $u < v$ extracted from a Delaunay triangulation,
// storing its length, midpoint, and up to two incident triangle indices.
struct DelaunayEdge {
    size_t u{0};
    size_t v{0};
    utils::Length length{utils::length(0.0)};
    utils::Position2d midpoint{utils::pos2d(0.0, 0.0)};
    std::optional<size_t> tri_a{};
    std::optional<size_t> tri_b{};
};

// Complete 2D Delaunay triangulation mesh consisting of CCW triangles and unique undirected edges.
struct DelaunayMesh {
    std::vector<DelaunayTriangle> triangles{};
    std::vector<DelaunayEdge> edges{};
};

// Returns true when query_point lies strictly inside tri's circumcircle (within relative tolerance rel_eps).
[[nodiscard]] bool point_strictly_inside_circumcircle(
    const utils::Position2d& query_point,
    const DelaunayTriangle& tri,
    double rel_eps = 1.0e-9
) noexcept;

// Computes the 2D Bowyer-Watson Delaunay triangulation of a set of 2D world positions.
[[nodiscard]] DelaunayMesh compute_delaunay_triangulation(
    std::span<const utils::Position2d> points
);

} // namespace planning

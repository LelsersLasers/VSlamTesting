#include "planning/delaunay.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

#include <Eigen/Core>

namespace planning {

namespace {

// Minimum twice-signed-area threshold $|(b - a) \times (c - a)|$ for a non-collinear triangle ($m^2$).
inline constexpr double MIN_TRIANGLE_TWICE_AREA_M2 = 1.0e-8;

// Minimum Euclidean separation between distinct input vertices ($m$).
inline constexpr double MIN_DISTINCT_VERTEX_SEPARATION_M = 1.0e-4;

// Scale factor for the enclosing super-triangle relative to the point-cloud bounding span.
inline constexpr double SUPER_TRIANGLE_SPAN_SCALE = 20.0;

// Internal working triangle representation caching raw meter coordinates of circumcenter and circumradius squared.
struct WorkingTriangle {
    std::array<size_t, 3> v{0, 0, 0};
};

// Undirected edge between two vertex indices $(a, b)$ canonicalized so $u = \min(a, b)$ and $v = \max(a, b)$.
struct IndexedEdge {
    size_t u{0};
    size_t v{0};

    constexpr IndexedEdge(size_t a, size_t b) noexcept
        : u(std::min(a, b)),
          v(std::max(a, b)) {}

    [[nodiscard]] constexpr bool operator==(const IndexedEdge&) const noexcept = default;
};

// Computes the 2D cross product $(b - a) \times (c - a)$ (twice the signed area of $\triangle abc$).
[[nodiscard]] double twice_signed_triangle_area_m2(
    const Eigen::Vector2d& a,
    const Eigen::Vector2d& b,
    const Eigen::Vector2d& c
) noexcept {
    return (b.x() - a.x()) * (c.y() - a.y()) -
           (b.y() - a.y()) * (c.x() - a.x());
}

// Constructs a CCW-oriented WorkingTriangle, or returns std::nullopt if the 3 vertices are collinear.
[[nodiscard]] std::optional<WorkingTriangle> make_working_triangle(
    size_t i0,
    size_t i1,
    size_t i2,
    std::span<const Eigen::Vector2d> coords_m
) noexcept {
    const Eigen::Vector2d& a = coords_m[i0];
    const Eigen::Vector2d& b = coords_m[i1];
    const Eigen::Vector2d& c = coords_m[i2];

    const double area2 = twice_signed_triangle_area_m2(a, b, c);
    if (std::abs(area2) <= MIN_TRIANGLE_TWICE_AREA_M2) {
        return std::nullopt;
    }

    // Orient vertices counter-clockwise so $area2 > 0$.
    if (area2 < 0.0) {
        std::swap(i1, i2);
    }

    return WorkingTriangle{.v = {i0, i1, i2}};
}

// Returns true when point_m lies strictly inside the circumcircle of CCW triangle (a, b, c)
// using the 3x3 shifted incircle determinant (avoids explicit super-triangle circumcenter cancellation).
[[nodiscard]] bool is_point_in_working_circumcircle(
    const Eigen::Vector2d& point_m,
    const WorkingTriangle& tri,
    std::span<const Eigen::Vector2d> coords_m
) noexcept {
    const Eigen::Vector2d ad = coords_m[tri.v[0]] - point_m;
    const Eigen::Vector2d bd = coords_m[tri.v[1]] - point_m;
    const Eigen::Vector2d cd = coords_m[tri.v[2]] - point_m;

    const double ad_sq = ad.squaredNorm();
    const double bd_sq = bd.squaredNorm();
    const double cd_sq = cd.squaredNorm();

    const double det =
        ad.x() * (bd.y() * cd_sq - bd_sq * cd.y()) -
        ad.y() * (bd.x() * cd_sq - bd_sq * cd.x()) +
        ad_sq  * (bd.x() * cd.y() - bd.y() * cd.x());
    return det > 0.0;
}

// Extracts unique undirected edges and their incident triangle indices in $O(T \log T)$ via sort-and-merge.
[[nodiscard]] std::vector<DelaunayEdge> extract_unique_edges(
    std::span<const DelaunayTriangle> triangles,
    std::span<const Eigen::Vector2d> coords_m
) {
    struct HalfEdge {
        size_t u{0};
        size_t v{0};
        size_t tri_idx{0};
    };

    std::vector<HalfEdge> half_edges;
    half_edges.reserve(triangles.size() * 3);
    auto push_half_edge = [&](size_t a, size_t b, size_t tri_idx) {
        half_edges.push_back(HalfEdge{
            .u = std::min(a, b),
            .v = std::max(a, b),
            .tri_idx = tri_idx
        });
    };

    for (size_t t_idx = 0; t_idx < triangles.size(); ++t_idx) {
        const auto& v = triangles[t_idx].vertices;
        push_half_edge(v[0], v[1], t_idx);
        push_half_edge(v[1], v[2], t_idx);
        push_half_edge(v[2], v[0], t_idx);
    }

    std::ranges::sort(half_edges, [](const HalfEdge& lhs, const HalfEdge& rhs) {
        if (lhs.u != rhs.u) {
            return lhs.u < rhs.u;
        }
        if (lhs.v != rhs.v) {
            return lhs.v < rhs.v;
        }
        return lhs.tri_idx < rhs.tri_idx;
    });

    std::vector<DelaunayEdge> edges;
    edges.reserve(half_edges.size());
    for (size_t i = 0; i < half_edges.size();) {
        const size_t u = half_edges[i].u;
        const size_t v = half_edges[i].v;
        const std::optional<size_t> tri_a = half_edges[i].tri_idx;
        std::optional<size_t> tri_b{};

        size_t j = i + 1;
        while (j < half_edges.size() && half_edges[j].u == u && half_edges[j].v == v) {
            if (!tri_b.has_value()) {
                tri_b = half_edges[j].tri_idx;
            }
            ++j;
        }

        const Eigen::Vector2d& pu = coords_m[u];
        const Eigen::Vector2d& pv = coords_m[v];
        edges.push_back(DelaunayEdge{
            .u = u,
            .v = v,
            .length = utils::length((pv - pu).norm()),
            .midpoint = utils::pos2d(0.5 * (pu + pv)),
            .tri_a = tri_a,
            .tri_b = tri_b
        });
        i = j;
    }
    return edges;
}

// Builds fallback sequential edges along the principal axis when input points are collinear or $N = 2$.
[[nodiscard]] std::vector<DelaunayEdge> build_collinear_fallback_edges(
    std::span<const size_t> valid_indices,
    std::span<const Eigen::Vector2d> coords_m
) {
    if (valid_indices.size() < 2) {
        return {};
    }

    // Compute principal axis direction from the 2x2 point scatter matrix so vertical/diagonal lines sort cleanly.
    Eigen::Vector2d mean = Eigen::Vector2d::Zero();
    for (size_t idx : valid_indices) {
        mean += coords_m[idx];
    }
    mean /= static_cast<double>(valid_indices.size());
    double sxx = 0.0;
    double sxy = 0.0;
    double syy = 0.0;
    for (size_t idx : valid_indices) {
        const Eigen::Vector2d d = coords_m[idx] - mean;
        sxx += d.x() * d.x();
        sxy += d.x() * d.y();
        syy += d.y() * d.y();
    }
    const double theta = 0.5 * std::atan2(2.0 * sxy, sxx - syy);
    const Eigen::Vector2d axis(std::cos(theta), std::sin(theta));

    std::vector<size_t> sorted_idx(valid_indices.begin(), valid_indices.end());
    std::ranges::sort(sorted_idx, [&](size_t a, size_t b) {
        const double pa = (coords_m[a] - mean).dot(axis);
        const double pb = (coords_m[b] - mean).dot(axis);
        return pa < pb;
    });

    std::vector<DelaunayEdge> edges;
    edges.reserve(sorted_idx.size() - 1);
    for (size_t k = 1; k < sorted_idx.size(); ++k) {
        const size_t u = std::min(sorted_idx[k - 1], sorted_idx[k]);
        const size_t v = std::max(sorted_idx[k - 1], sorted_idx[k]);
        const Eigen::Vector2d& pu = coords_m[u];
        const Eigen::Vector2d& pv = coords_m[v];
        edges.push_back(DelaunayEdge{
            .u = u,
            .v = v,
            .length = utils::length((pv - pu).norm()),
            .midpoint = utils::pos2d(0.5 * (pu + pv)),
            .tri_a = std::nullopt,
            .tri_b = std::nullopt
        });
    }
    return edges;
}

} // namespace

bool point_strictly_inside_circumcircle(
    const utils::Position2d& query_point,
    const DelaunayTriangle& tri,
    double rel_eps
) noexcept {
    const Eigen::Vector2d q_m = utils::siValue(query_point);
    const Eigen::Vector2d c_m = utils::siValue(tri.circumcenter);
    const double r_m = utils::siValue(tri.circumradius);
    const double r_sq = r_m * r_m;
    const double dist_sq = (q_m - c_m).squaredNorm();
    const double margin = rel_eps * std::max(1.0, r_sq);
    return dist_sq < (r_sq - margin);
}

DelaunayMesh compute_delaunay_triangulation(
    std::span<const utils::Position2d> points
) {
    DelaunayMesh mesh;
    const size_t n = points.size();
    if (n < 2) {
        return mesh;
    }

    // Extract raw meter coordinates and deduplicate near-coincident vertices.
    std::vector<Eigen::Vector2d> coords_m(n + 3, Eigen::Vector2d::Zero());
    std::vector<size_t> unique_indices;
    unique_indices.reserve(n);

    double min_x =  1.0e30;
    double max_x = -1.0e30;
    double min_y =  1.0e30;
    double max_y = -1.0e30;

    for (size_t i = 0; i < n; ++i) {
        const Eigen::Vector2d pt_m = utils::siValue(points[i]);
        coords_m[i] = pt_m;
        if (!pt_m.allFinite()) {
            continue;
        }

        bool is_duplicate = false;
        for (size_t prev_idx : unique_indices) {
            if ((pt_m - coords_m[prev_idx]).squaredNorm() <
                MIN_DISTINCT_VERTEX_SEPARATION_M * MIN_DISTINCT_VERTEX_SEPARATION_M) {
                is_duplicate = true;
                break;
            }
        }
        if (is_duplicate) {
            continue;
        }

        unique_indices.push_back(i);
        min_x = std::min(min_x, pt_m.x());
        max_x = std::max(max_x, pt_m.x());
        min_y = std::min(min_y, pt_m.y());
        max_y = std::max(max_y, pt_m.y());
    }

    if (unique_indices.size() < 2) {
        return mesh;
    }
    if (unique_indices.size() == 2) {
        mesh.edges = build_collinear_fallback_edges(unique_indices, coords_m);
        return mesh;
    }

    // Construct an enclosing super-triangle at indices (n, n + 1, n + 2).
    const double span = std::max({1.0, max_x - min_x, max_y - min_y});
    const double mid_x = 0.5 * (min_x + max_x);
    const double mid_y = 0.5 * (min_y + max_y);
    const double delta = SUPER_TRIANGLE_SPAN_SCALE * span;

    const size_t super_v0 = n;
    const size_t super_v1 = n + 1;
    const size_t super_v2 = n + 2;
    coords_m[super_v0] = Eigen::Vector2d(mid_x - 2.0 * delta, mid_y - delta);
    coords_m[super_v1] = Eigen::Vector2d(mid_x + 2.0 * delta, mid_y - delta);
    coords_m[super_v2] = Eigen::Vector2d(mid_x,               mid_y + 2.0 * delta);

    std::vector<WorkingTriangle> working_tris;
    working_tris.reserve(unique_indices.size() * 2 + 4);
    if (const auto super_tri = make_working_triangle(super_v0, super_v1, super_v2, coords_m);
        super_tri.has_value()) {
        working_tris.push_back(*super_tri);
    }

    std::vector<IndexedEdge> polygon_edges;
    std::vector<WorkingTriangle> surviving_tris;

    // Bowyer-Watson incremental point insertion.
    for (size_t pt_idx : unique_indices) {
        const Eigen::Vector2d& pt_m = coords_m[pt_idx];
        polygon_edges.clear();
        surviving_tris.clear();
        surviving_tris.reserve(working_tris.size() + 6);

        for (const WorkingTriangle& tri : working_tris) {
            if (is_point_in_working_circumcircle(pt_m, tri, coords_m)) {
                polygon_edges.emplace_back(tri.v[0], tri.v[1]);
                polygon_edges.emplace_back(tri.v[1], tri.v[2]);
                polygon_edges.emplace_back(tri.v[2], tri.v[0]);
            } else {
                surviving_tris.push_back(tri);
            }
        }

        // Retain only boundary edges of the cavity (edges that appear exactly once among bad triangles).
        std::ranges::sort(polygon_edges, [](const IndexedEdge& lhs, const IndexedEdge& rhs) {
            return (lhs.u != rhs.u) ? (lhs.u < rhs.u) : (lhs.v < rhs.v);
        });
        for (size_t i = 0; i < polygon_edges.size();) {
            size_t j = i + 1;
            while (j < polygon_edges.size() && polygon_edges[j] == polygon_edges[i]) {
                ++j;
            }
            if (j == i + 1) {
                if (const auto new_tri = make_working_triangle(
                        polygon_edges[i].u,
                        polygon_edges[i].v,
                        pt_idx,
                        coords_m
                    );
                    new_tri.has_value()) {
                    surviving_tris.push_back(*new_tri);
                }
            }
            i = j;
        }

        working_tris = std::move(surviving_tris);
    }

    // Discard triangles incident to the artificial super-triangle vertices and compute circumcircles on final triangles only.
    mesh.triangles.reserve(working_tris.size());
    for (const WorkingTriangle& tri : working_tris) {
        if (tri.v[0] >= n || tri.v[1] >= n || tri.v[2] >= n) {
            continue;
        }
        const Eigen::Vector2d& p0 = coords_m[tri.v[0]];
        const Eigen::Vector2d d1 = coords_m[tri.v[1]] - p0;
        const Eigen::Vector2d d2 = coords_m[tri.v[2]] - p0;
        const double denom = 2.0 * (d1.x() * d2.y() - d1.y() * d2.x());
        Eigen::Vector2d center_m = p0;
        double radius_m = 0.0;
        if (std::abs(denom) > MIN_TRIANGLE_TWICE_AREA_M2) {
            const double d1_sq = d1.squaredNorm();
            const double d2_sq = d2.squaredNorm();
            const Eigen::Vector2d rel_center(
                (d2.y() * d1_sq - d1.y() * d2_sq) / denom,
                (d1.x() * d2_sq - d2.x() * d1_sq) / denom
            );
            if (rel_center.allFinite()) {
                center_m = p0 + rel_center;
                radius_m = rel_center.norm();
            }
        }
        mesh.triangles.push_back(DelaunayTriangle{
            .vertices = tri.v,
            .circumcenter = utils::pos2d(center_m),
            .circumradius = utils::length(radius_m)
        });
    }

    if (mesh.triangles.empty()) {
        mesh.edges = build_collinear_fallback_edges(unique_indices, coords_m);
        return mesh;
    }

    mesh.edges = extract_unique_edges(mesh.triangles, coords_m);
    return mesh;
}

} // namespace planning

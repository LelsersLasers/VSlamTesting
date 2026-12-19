#pragma once

#include <algorithm>
#include <cmath>

#include <Eigen/Core>

#include "planning/boundary_corridor.hpp"
#include "utils/cone_types.hpp"
#include "utils/quantities.hpp"

namespace planning::detail {

inline constexpr double MIN_SAFE_HALF_WIDTH_M = 0.20;

// Returns true if segments $(a, b)$ and $(c, d)$ strictly intersect in their interiors.
[[nodiscard]] inline bool segments_strictly_intersect(
    const Eigen::Vector2d& a,
    const Eigen::Vector2d& b,
    const Eigen::Vector2d& c,
    const Eigen::Vector2d& d
) noexcept {
    auto cross2 = [](const Eigen::Vector2d& u, const Eigen::Vector2d& v) noexcept {
        return u.x() * v.y() - u.y() * v.x();
    };
    const Eigen::Vector2d ab = b - a;
    const Eigen::Vector2d cd = d - c;
    const double d1 = cross2(ab, c - a);
    const double d2 = cross2(ab, d - a);
    const double d3 = cross2(cd, a - c);
    const double d4 = cross2(cd, b - c);
    return (d1 * d2 < -1.0e-7) && (d3 * d4 < -1.0e-7);
}

// Shortest arc-length distance between two stations on $[0, L]$ (wrapping modulo $L$ when periodic).
[[nodiscard]] inline double circular_arc_distance_m(
    double s_a,
    double s_b,
    double total_len_m,
    bool periodic
) noexcept {
    double diff = std::abs(s_a - s_b);
    if (periodic && total_len_m > 1.0e-4) {
        diff = std::min(diff, total_len_m - diff);
    }
    return diff;
}

// Clamps a rail half-width $w$ against centerline curvature $\kappa$ so the parallel offset curve
// never cusps or self-intersects ($1 - \sigma \kappa w \ge \epsilon$, where $\sigma = +1$ Left, $-1$ Right).
[[nodiscard]] inline double clamp_half_width_for_curvature(
    double raw_half_width_m,
    double kappa_inv_m,
    double side_sign,
    double min_clearance_ratio
) noexcept {
    double w = std::max(MIN_SAFE_HALF_WIDTH_M, raw_half_width_m);
    const double signed_k = side_sign * kappa_inv_m;
    const double max_ratio = std::clamp(1.0 - min_clearance_ratio, 0.10, 0.95);
    if (signed_k > 1.0e-5) {
        const double max_non_cusp_w = max_ratio / signed_k;
        w = std::min(w, std::max(MIN_SAFE_HALF_WIDTH_M, max_non_cusp_w));
    }
    return w;
}

// Evaluates $\mathbf{B}_L(s) = \mathbf{S}(s) + w_L(s)\,\mathbf{n}_L(s)$ and $\mathbf{B}_R(s) = \mathbf{S}(s) - w_R(s)\,\mathbf{n}_L(s)$.
[[nodiscard]] inline CorridorSamplePoint make_corridor_sample(
    const SplineSamplePoint& center_sp,
    double raw_left_w_m,
    double raw_right_w_m,
    double min_clearance_ratio,
    double left_support_dist_m = 0.0,
    double right_support_dist_m = 0.0,
    double gap_threshold_m = 5.5
) noexcept {
    const double kappa = utils::siValue(center_sp.curvature);
    const double w_l = clamp_half_width_for_curvature(
        raw_left_w_m,
        kappa,
        +1.0,
        min_clearance_ratio
    );
    const double w_r = clamp_half_width_for_curvature(
        raw_right_w_m,
        kappa,
        -1.0,
        min_clearance_ratio
    );

    const double psi = utils::siValue(center_sp.heading);
    const Eigen::Vector2d center_m = utils::siValue(center_sp.position);
    const Eigen::Vector2d left_normal(-std::sin(psi), std::cos(psi));

    return CorridorSamplePoint{
        .arc_length = center_sp.arc_length,
        .left_half_width = utils::length(w_l),
        .right_half_width = utils::length(w_r),
        .left_position = utils::pos2d(center_m + w_l * left_normal),
        .right_position = utils::pos2d(center_m - w_r * left_normal),
        .left_support_distance = utils::length(left_support_dist_m),
        .right_support_distance = utils::length(right_support_dist_m),
        .left_gap_bridged = (left_support_dist_m > gap_threshold_m),
        .right_gap_bridged = (right_support_dist_m > gap_threshold_m)
    };
}

} // namespace planning::detail

#pragma once

#include <optional>
#include <span>

#include <Eigen/Core>

#include "geometry/se2.hpp"
#include "utils/quantities.hpp"

namespace geometry {

// Computes the spatial RMS spread $s = \sqrt{\frac{1}{N} \sum_i \|\mathbf{p}_i - \bar{\mathbf{p}}\|_2^2}$ of a 2D point set.
[[nodiscard]] utils::Length compute_rms_point_spread(
    std::span<const Eigen::Vector2d> points_m
) noexcept;

// Weighted 2D rigid Kabsch/SVD solver finding $T = (R(\psi), \mathbf{t}) \in \mathrm{SE}(2)$ that minimizes:
// $$ \sum_i w_i \| R(\psi)\,\mathbf{p}_i + \mathbf{t} - \mathbf{q}_i \|_2^2 $$
// If `weights` is empty, uniform weights $w_i = 1$ are used. Returns std::nullopt when degenerate or $< 2$ pairs.
[[nodiscard]] std::optional<Pose2d> solve_weighted_kabsch_se2(
    std::span<const Eigen::Vector2d> src_points_m,
    std::span<const Eigen::Vector2d> dst_points_m,
    std::span<const double> weights = {}
) noexcept;

} // namespace geometry

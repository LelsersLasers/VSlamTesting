#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "utils/quantities.hpp"

namespace planning {

inline constexpr utils::Length DEFAULT_SPLINE_SAMPLE_STEP = utils::length(0.25);
inline constexpr utils::Length DEFAULT_NOMINAL_TRACK_WIDTH = utils::length(3.5);

// 1D cubic polynomial $p(\tau) = a + b\tau + c\tau^2 + d\tau^3$ parameterized over $\tau \in [0, h]$.
struct CubicPoly1d {
    double a{0.0};
    double b{0.0};
    double c{0.0};
    double d{0.0};

    [[nodiscard]] constexpr double eval(double tau) const noexcept {
        return this->a + tau * (this->b + tau * (this->c + tau * this->d));
    }

    [[nodiscard]] constexpr double deriv1(double tau) const noexcept {
        return this->b + tau * (2.0 * this->c + 3.0 * tau * this->d);
    }

    [[nodiscard]] constexpr double deriv2(double tau) const noexcept {
        return 2.0 * this->c + 6.0 * tau * this->d;
    }
};

// Single 2D cubic spline segment $\mathbf{S}_k(\tau) = (x_k(\tau), y_k(\tau))^\top$ for $\tau \in [0, h_k]$.
struct CubicSplineSegment2d {
    double knot_u0{0.0};
    double knot_h{1.0};
    utils::Length arc_s0{utils::length(0.0)};
    utils::Length arc_length{utils::length(0.0)};
    CubicPoly1d x_poly{};
    CubicPoly1d y_poly{};
    utils::Length start_width{DEFAULT_NOMINAL_TRACK_WIDTH};
    utils::Length end_width{DEFAULT_NOMINAL_TRACK_WIDTH};
};

// Sampled state along a 2D cubic spline parameterized by cumulative arc length $s$.
struct SplineSamplePoint {
    utils::Length arc_length{utils::length(0.0)};
    utils::Position2d position{utils::pos2d(0.0, 0.0)};
    utils::Angle heading{utils::angle(0.0)};
    utils::Curvature curvature{utils::curvature(0.0)};
    utils::Length track_width{DEFAULT_NOMINAL_TRACK_WIDTH};
};

// Fitted 2D cubic spline (nonperiodic for partial tracks, periodic for confirmed closed loops)
// supporting exact analytical heading and curvature evaluation at any arc length $s$.
struct CubicSpline2d {
    bool periodic{false};
    utils::Length total_arc_length{utils::length(0.0)};
    utils::Curvature max_abs_curvature{utils::curvature(0.0)};
    utils::Curvature rms_curvature{utils::curvature(0.0)};
    std::vector<CubicSplineSegment2d> segments{};
    std::vector<SplineSamplePoint> samples{};

    [[nodiscard]] constexpr bool valid() const noexcept {
        return !this->segments.empty() && !this->samples.empty();
    }

    // Evaluates position $\mathbf{S}(s)$, heading $\psi(s)$, curvature $\kappa(s)$, and track width at arc length $s$.
    [[nodiscard]] SplineSamplePoint evaluate_at_arc_length(
        utils::Length s
    ) const noexcept;
};

// Fits a $C^2$ nonperiodic natural cubic spline through ordered open-track control points.
[[nodiscard]] CubicSpline2d fit_nonperiodic_cubic_spline(
    std::span<const utils::Position2d> control_points,
    std::span<const utils::Length> knot_widths = {},
    utils::Length sample_step = DEFAULT_SPLINE_SAMPLE_STEP
);

// Fits a $C^2$ periodic cubic spline through ordered closed-loop control points, enforcing
// exact position, tangent, and curvature continuity across the wrap-around seam $s = 0 \equiv L$.
[[nodiscard]] CubicSpline2d fit_periodic_cubic_spline(
    std::span<const utils::Position2d> control_points,
    std::span<const utils::Length> knot_widths = {},
    utils::Length sample_step = DEFAULT_SPLINE_SAMPLE_STEP
);

} // namespace planning

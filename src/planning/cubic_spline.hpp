#pragma once

#include <cstddef>
#include <optional>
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

// Single 1D cubic spline segment $w_k(\tau)$ over $\tau \in [0, h_k]$ starting at domain coordinate $s_0$.
struct CubicSpline1dSegment {
    double s0{0.0};
    double h{1.0};
    CubicPoly1d poly{};
};

// Fitted 1D $C^2$ cubic spline over $s \in [0, L]$ (nonperiodic or periodic with wrap-around at $s = 0 \equiv L$).
struct CubicSpline1d {
    bool periodic{false};
    double domain_length{0.0};
    std::vector<CubicSpline1dSegment> segments{};

    [[nodiscard]] constexpr bool valid() const noexcept {
        return !this->segments.empty() && this->domain_length > 0.0;
    }

    // Evaluates $w(s)$, $w'(s)$, or $w''(s)$ at domain coordinate $s$.
    [[nodiscard]] double eval(double s) const noexcept;
    [[nodiscard]] double deriv1(double s) const noexcept;
    [[nodiscard]] double deriv2(double s) const noexcept;
};

// Weighted scalar observation $(s_i, y_i, \omega_i)$ used for 1D smoothing cubic spline fitting.
struct ScalarSample1d {
    double s{0.0};
    double value{0.0};
    double weight{1.0};
};

// Regularization and discretization parameters for penalized 1D smoothing cubic splines.
struct SmoothingSpline1dConfig {
    double knot_spacing{2.0};
    size_t min_knots{4};
    size_t max_knots{120};
    double smoothness_weight{4.0};
    double prior_weight{0.04};
    double nominal_value{1.75};
    double min_value{0.5};
    double max_value{4.0};
};

// Fits a $C^2$ penalized smoothing cubic spline (nonperiodic or periodic) over $[0, L]$
// minimizing weighted observation residuals plus second-derivative smoothness and nominal-prior penalties.
[[nodiscard]] CubicSpline1d fit_smoothing_cubic_spline_1d(
    double domain_length,
    bool periodic,
    std::span<const ScalarSample1d> observations,
    const SmoothingSpline1dConfig& config = {}
);

// Closest-point Frenet projection of a 2D world point onto a CubicSpline2d.
struct SplineProjectionResult {
    bool valid{false};
    utils::Length arc_length{utils::length(0.0)};
    utils::Position2d closest_point{utils::pos2d(0.0, 0.0)};
    utils::Angle heading{utils::angle(0.0)};
    utils::Curvature curvature{utils::curvature(0.0)};
    // Signed lateral offset along the left unit normal $\mathbf{n}_L = (-\sin\psi, \cos\psi)^\top$ (> 0 Left, < 0 Right).
    utils::Length signed_lateral_offset{utils::length(0.0)};
    utils::Length distance{utils::length(0.0)};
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

    // Projects a 2D point onto the spline to compute its closest arc length $s$ and signed lateral offset $d$.
    // When s_hint and max_hint_window are provided, restricts the coarse search to $[s_{\text{hint}} - W, s_{\text{hint}} + W]$.
    [[nodiscard]] SplineProjectionResult project_point(
        const utils::Position2d& point,
        std::optional<utils::Length> s_hint = std::nullopt,
        std::optional<utils::Length> max_hint_window = std::nullopt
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

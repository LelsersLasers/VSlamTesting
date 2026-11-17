#include "planning/cubic_spline.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

#include <Eigen/Cholesky>
#include <Eigen/Core>

namespace planning {

namespace {

inline constexpr double MIN_KNOT_CHORD_M = 1.0e-4;
inline constexpr double MIN_DERIVATIVE_NORM = 1.0e-9;

// 5-point Gauss-Legendre quadrature nodes and weights mapped to $[-1, 1]$.
inline constexpr std::array<double, 5> GL5_NODES = {
    -0.9061798459386640,
    -0.5384693101056831,
     0.0,
     0.5384693101056831,
     0.9061798459386640
};
inline constexpr std::array<double, 5> GL5_WEIGHTS = {
     0.2369268850561891,
     0.4786286704993665,
     0.5688888888888889,
     0.4786286704993665,
     0.2369268850561891
};

struct CleanedKnots {
    std::vector<Eigen::Vector2d> pts{};
    std::vector<utils::Length> widths{};
};

// Filters non-finite or near-duplicate consecutive control points and normalizes optional knot widths.
[[nodiscard]] CleanedKnots clean_control_points(
    std::span<const utils::Position2d> control_points,
    std::span<const utils::Length> knot_widths,
    bool is_periodic
) {
    CleanedKnots out;
    out.pts.reserve(control_points.size());
    out.widths.reserve(control_points.size());

    for (size_t i = 0; i < control_points.size(); ++i) {
        const Eigen::Vector2d pt_m = utils::siValue(control_points[i]);
        if (!pt_m.allFinite()) {
            continue;
        }
        const utils::Length w = (i < knot_widths.size())
            ? knot_widths[i]
            : DEFAULT_NOMINAL_TRACK_WIDTH;

        if (!out.pts.empty() &&
            (pt_m - out.pts.back()).norm() < MIN_KNOT_CHORD_M) {
            continue;
        }
        out.pts.push_back(pt_m);
        out.widths.push_back(w);
    }

    // If periodic and the caller duplicated the start point at the end, strip the duplicate tail knot.
    if (is_periodic && out.pts.size() >= 2 &&
        (out.pts.back() - out.pts.front()).norm() < MIN_KNOT_CHORD_M) {
        out.pts.pop_back();
        out.widths.pop_back();
    }

    return out;
}

// Integrates arc length $\int_0^\tau \sqrt{\dot{x}(\xi)^2 + \dot{y}(\xi)^2}\,d\xi$ on a segment using 5-point Gauss-Legendre quadrature.
[[nodiscard]] double integrate_segment_arc_length_m(
    const CubicSplineSegment2d& seg,
    double tau_end
) noexcept {
    const double clamped_tau = std::clamp(tau_end, 0.0, seg.knot_h);
    if (clamped_tau <= 0.0) {
        return 0.0;
    }

    const double half_tau = 0.5 * clamped_tau;
    double sum = 0.0;
    for (size_t i = 0; i < GL5_NODES.size(); ++i) {
        const double xi = half_tau * (1.0 + GL5_NODES[i]);
        const double dx = seg.x_poly.deriv1(xi);
        const double dy = seg.y_poly.deriv1(xi);
        sum += GL5_WEIGHTS[i] * std::hypot(dx, dy);
    }
    return half_tau * sum;
}

// Evaluates position, analytical heading $\psi = \operatorname{atan2}(\dot{y}, \dot{x})$, and signed curvature
// $\kappa = (\dot{x}\ddot{y} - \ddot{x}\dot{y}) / (\dot{x}^2 + \dot{y}^2)^{3/2}$ on seg at local parameter $\tau \in [0, h_k]$.
[[nodiscard]] SplineSamplePoint evaluate_segment_at_tau(
    const CubicSplineSegment2d& seg,
    double tau,
    utils::Length arc_s
) noexcept {
    const double t = std::clamp(tau, 0.0, seg.knot_h);
    const double x = seg.x_poly.eval(t);
    const double y = seg.y_poly.eval(t);
    const double dx = seg.x_poly.deriv1(t);
    const double dy = seg.y_poly.deriv1(t);
    const double ddx = seg.x_poly.deriv2(t);
    const double ddy = seg.y_poly.deriv2(t);

    const double speed_param = std::hypot(dx, dy);
    const double heading_rad = (speed_param > MIN_DERIVATIVE_NORM)
        ? std::atan2(dy, dx)
        : 0.0;

    double kappa_inv_m = 0.0;
    if (speed_param > MIN_DERIVATIVE_NORM) {
        const double denom = speed_param * speed_param * speed_param;
        kappa_inv_m = (dx * ddy - ddx * dy) / denom;
    }

    const double frac = (seg.knot_h > MIN_KNOT_CHORD_M) ? (t / seg.knot_h) : 0.0;
    const double w_m =
        (1.0 - frac) * utils::siValue(seg.start_width) +
        frac * utils::siValue(seg.end_width);

    return SplineSamplePoint{
        .arc_length = arc_s,
        .position = utils::pos2d(x, y),
        .heading = utils::angle(heading_rad),
        .curvature = utils::curvature(kappa_inv_m),
        .track_width = utils::length(w_m)
    };
}

// Inverts $s(\tau) = s_{\text{local}}$ on seg using damped Newton-Raphson iterations over Gauss-Legendre quadrature.
[[nodiscard]] double find_tau_for_local_arc_length(
    const CubicSplineSegment2d& seg,
    double target_local_s_m
) noexcept {
    const double seg_len_m = utils::siValue(seg.arc_length);
    if (target_local_s_m <= 0.0 || seg_len_m <= MIN_KNOT_CHORD_M) {
        return 0.0;
    }
    if (target_local_s_m >= seg_len_m) {
        return seg.knot_h;
    }

    double tau = seg.knot_h * (target_local_s_m / seg_len_m);
    for (int32_t iter = 0; iter < 5; ++iter) {
        const double s_est = integrate_segment_arc_length_m(seg, tau);
        const double err = s_est - target_local_s_m;
        if (std::abs(err) <= 1.0e-9) {
            break;
        }
        const double speed_param = std::hypot(
            seg.x_poly.deriv1(tau),
            seg.y_poly.deriv1(tau)
        );
        if (speed_param <= MIN_DERIVATIVE_NORM) {
            break;
        }
        tau = std::clamp(tau - err / speed_param, 0.0, seg.knot_h);
    }
    return tau;
}

// Builds a CubicPoly1d on $[0, h_k]$ given endpoint values $(y_0, y_1)$ and half-second-derivatives $(m_0, m_1) = \frac{1}{2}(y_0'', y_1'')$.
[[nodiscard]] CubicPoly1d build_cubic_poly_from_moments(
    double y0,
    double y1,
    double m0,
    double m1,
    double h
) noexcept {
    return CubicPoly1d{
        .a = y0,
        .b = (y1 - y0) / h - (h / 3.0) * (2.0 * m0 + m1),
        .c = m0,
        .d = (m1 - m0) / (3.0 * h)
    };
}

// Populates cumulative segment arc lengths, uniform arc-length samples, and curvature statistics on spline.
void finalize_spline_arc_length_and_samples(
    CubicSpline2d& spline,
    utils::Length sample_step
) {
    double cum_s_m = 0.0;
    for (CubicSplineSegment2d& seg : spline.segments) {
        seg.arc_s0 = utils::length(cum_s_m);
        const double seg_s_m = integrate_segment_arc_length_m(seg, seg.knot_h);
        seg.arc_length = utils::length(seg_s_m);
        cum_s_m += seg_s_m;
    }
    spline.total_arc_length = utils::length(cum_s_m);

    if (cum_s_m <= MIN_KNOT_CHORD_M || spline.segments.empty()) {
        return;
    }

    const double step_m = std::max(0.05, utils::siValue(sample_step));
    const size_t num_intervals = std::max<size_t>(
        2,
        static_cast<size_t>(std::ceil(cum_s_m / step_m))
    );
    const double actual_step_m = cum_s_m / static_cast<double>(num_intervals);

    spline.samples.clear();
    spline.samples.reserve(num_intervals + 1);

    double max_abs_k = 0.0;
    double sum_k_sq = 0.0;

    for (size_t i = 0; i <= num_intervals; ++i) {
        const double s_m = (i == num_intervals)
            ? cum_s_m
            : (static_cast<double>(i) * actual_step_m);
        SplineSamplePoint pt;
        if (i == num_intervals) {
            const CubicSplineSegment2d& last_seg = spline.segments.back();
            pt = evaluate_segment_at_tau(
                last_seg,
                last_seg.knot_h,
                spline.total_arc_length
            );
        } else {
            pt = spline.evaluate_at_arc_length(utils::length(s_m));
        }

        const double abs_k = std::abs(utils::siValue(pt.curvature));
        max_abs_k = std::max(max_abs_k, abs_k);
        const double trapz_weight = (i == 0 || i == num_intervals) ? 0.5 : 1.0;
        sum_k_sq += trapz_weight * abs_k * abs_k;
        spline.samples.push_back(pt);
    }

    spline.max_abs_curvature = utils::curvature(max_abs_k);
    spline.rms_curvature = utils::curvature(
        std::sqrt(sum_k_sq / static_cast<double>(num_intervals))
    );
}

} // namespace

SplineSamplePoint CubicSpline2d::evaluate_at_arc_length(
    utils::Length s
) const noexcept {
    if (this->segments.empty()) {
        return SplineSamplePoint{};
    }

    const double total_m = utils::siValue(this->total_arc_length);
    if (total_m <= MIN_KNOT_CHORD_M) {
        return evaluate_segment_at_tau(this->segments.front(), 0.0, utils::length(0.0));
    }

    double query_m = utils::siValue(s);
    if (this->periodic) {
        query_m = std::fmod(query_m, total_m);
        if (query_m < 0.0) {
            query_m += total_m;
        }
    } else {
        query_m = std::clamp(query_m, 0.0, total_m);
    }

    // Binary search for the segment whose arc_s0 <= query_m.
    auto it = std::ranges::upper_bound(
        this->segments,
        utils::length(query_m),
        {},
        &CubicSplineSegment2d::arc_s0
    );
    if (it != this->segments.begin()) {
        --it;
    }

    const CubicSplineSegment2d& seg = *it;
    const double local_s_m = query_m - utils::siValue(seg.arc_s0);
    const double tau = find_tau_for_local_arc_length(seg, local_s_m);
    return evaluate_segment_at_tau(seg, tau, utils::length(query_m));
}

CubicSpline2d fit_nonperiodic_cubic_spline(
    std::span<const utils::Position2d> control_points,
    std::span<const utils::Length> knot_widths,
    utils::Length sample_step
) {
    CubicSpline2d spline;
    spline.periodic = false;

    const CleanedKnots cleaned = clean_control_points(control_points, knot_widths, false);
    const size_t n_pts = cleaned.pts.size();
    if (n_pts < 2) {
        return spline;
    }

    const size_t n_segs = n_pts - 1;
    std::vector<double> h(n_segs, 0.0);
    std::vector<double> u(n_pts, 0.0);
    for (size_t k = 0; k < n_segs; ++k) {
        h[k] = (cleaned.pts[k + 1] - cleaned.pts[k]).norm();
        u[k + 1] = u[k] + h[k];
    }

    // Solve for half-second-derivatives $M_k = \frac{1}{2} S''(u_k)$ with natural boundary conditions $M_0 = M_{n-1} = \mathbf{0}$.
    std::vector<Eigen::Vector2d> moments(n_pts, Eigen::Vector2d::Zero());
    if (n_pts >= 3) {
        const size_t m = n_pts - 2;
        Eigen::MatrixXd tri = Eigen::MatrixXd::Zero(
            static_cast<Eigen::Index>(m),
            static_cast<Eigen::Index>(m)
        );
        Eigen::Matrix<double, Eigen::Dynamic, 2> rhs(
            static_cast<Eigen::Index>(m),
            2
        );

        for (size_t i = 0; i < m; ++i) {
            const size_t k = i + 1;
            const auto idx = static_cast<Eigen::Index>(i);
            tri(idx, idx) = 2.0 * (h[k - 1] + h[k]);
            if (i > 0) {
                tri(idx, idx - 1) = h[k - 1];
            }
            if (i + 1 < m) {
                tri(idx, idx + 1) = h[k];
            }

            const Eigen::Vector2d diff_next =
                (cleaned.pts[k + 1] - cleaned.pts[k]) / h[k];
            const Eigen::Vector2d diff_prev =
                (cleaned.pts[k] - cleaned.pts[k - 1]) / h[k - 1];
            rhs.row(idx) = 3.0 * (diff_next - diff_prev).transpose();
        }

        const Eigen::Matrix<double, Eigen::Dynamic, 2> sol = tri.llt().solve(rhs);
        for (size_t i = 0; i < m; ++i) {
            moments[i + 1] = sol.row(static_cast<Eigen::Index>(i)).transpose();
        }
    }

    spline.segments.reserve(n_segs);
    for (size_t k = 0; k < n_segs; ++k) {
        spline.segments.push_back(CubicSplineSegment2d{
            .knot_u0 = u[k],
            .knot_h = h[k],
            .x_poly = build_cubic_poly_from_moments(
                cleaned.pts[k].x(),
                cleaned.pts[k + 1].x(),
                moments[k].x(),
                moments[k + 1].x(),
                h[k]
            ),
            .y_poly = build_cubic_poly_from_moments(
                cleaned.pts[k].y(),
                cleaned.pts[k + 1].y(),
                moments[k].y(),
                moments[k + 1].y(),
                h[k]
            ),
            .start_width = cleaned.widths[k],
            .end_width = cleaned.widths[k + 1]
        });
    }

    finalize_spline_arc_length_and_samples(spline, sample_step);
    return spline;
}

CubicSpline2d fit_periodic_cubic_spline(
    std::span<const utils::Position2d> control_points,
    std::span<const utils::Length> knot_widths,
    utils::Length sample_step
) {
    const CleanedKnots cleaned = clean_control_points(control_points, knot_widths, true);
    const size_t m = cleaned.pts.size();
    if (m < 3) {
        return fit_nonperiodic_cubic_spline(control_points, knot_widths, sample_step);
    }

    CubicSpline2d spline;
    spline.periodic = true;

    std::vector<double> h(m, 0.0);
    std::vector<double> u(m + 1, 0.0);
    for (size_t k = 0; k < m; ++k) {
        const size_t next_k = (k + 1) % m;
        h[k] = (cleaned.pts[next_k] - cleaned.pts[k]).norm();
        u[k + 1] = u[k] + h[k];
    }

    // Assemble cyclic SPD system for $M_0, \dots, M_{m-1}$ enforcing $C^0, C^1, C^2$ continuity at $u_0 \equiv u_m$.
    const auto dim = static_cast<Eigen::Index>(m);
    Eigen::MatrixXd cyclic_mat = Eigen::MatrixXd::Zero(dim, dim);
    Eigen::Matrix<double, Eigen::Dynamic, 2> rhs(dim, 2);

    for (size_t k = 0; k < m; ++k) {
        const size_t prev_k = (k + m - 1) % m;
        const size_t next_k = (k + 1) % m;
        const auto row = static_cast<Eigen::Index>(k);
        const auto col_prev = static_cast<Eigen::Index>(prev_k);
        const auto col_next = static_cast<Eigen::Index>(next_k);

        cyclic_mat(row, row) += 2.0 * (h[prev_k] + h[k]);
        cyclic_mat(row, col_prev) += h[prev_k];
        cyclic_mat(row, col_next) += h[k];

        const Eigen::Vector2d diff_next =
            (cleaned.pts[next_k] - cleaned.pts[k]) / h[k];
        const Eigen::Vector2d diff_prev =
            (cleaned.pts[k] - cleaned.pts[prev_k]) / h[prev_k];
        rhs.row(row) = 3.0 * (diff_next - diff_prev).transpose();
    }

    const Eigen::Matrix<double, Eigen::Dynamic, 2> moments = cyclic_mat.ldlt().solve(rhs);

    spline.segments.reserve(m);
    for (size_t k = 0; k < m; ++k) {
        const size_t next_k = (k + 1) % m;
        const Eigen::Vector2d m0 = moments.row(static_cast<Eigen::Index>(k)).transpose();
        const Eigen::Vector2d m1 = moments.row(static_cast<Eigen::Index>(next_k)).transpose();

        spline.segments.push_back(CubicSplineSegment2d{
            .knot_u0 = u[k],
            .knot_h = h[k],
            .x_poly = build_cubic_poly_from_moments(
                cleaned.pts[k].x(),
                cleaned.pts[next_k].x(),
                m0.x(),
                m1.x(),
                h[k]
            ),
            .y_poly = build_cubic_poly_from_moments(
                cleaned.pts[k].y(),
                cleaned.pts[next_k].y(),
                m0.y(),
                m1.y(),
                h[k]
            ),
            .start_width = cleaned.widths[k],
            .end_width = cleaned.widths[next_k]
        });
    }

    finalize_spline_arc_length_and_samples(spline, sample_step);
    return spline;
}

} // namespace planning

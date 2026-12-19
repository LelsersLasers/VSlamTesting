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

// Normalizes a query coordinate s into $[0, L]$ (clamped if nonperiodic, wrapped modulo $L$ if periodic).
[[nodiscard]] double normalize_domain_s(
    double s,
    double domain_length,
    bool periodic
) noexcept {
    if (domain_length <= MIN_KNOT_CHORD_M) {
        return 0.0;
    }
    if (periodic) {
        double wrapped = std::fmod(s, domain_length);
        if (wrapped < 0.0) {
            wrapped += domain_length;
        }
        return wrapped;
    }
    return std::clamp(s, 0.0, domain_length);
}

// Finds the 1D cubic segment and local parameter $\tau \in [0, h_k]$ containing query coordinate s.
[[nodiscard]] std::pair<const CubicSpline1dSegment*, double> locate_1d_segment(
    const CubicSpline1d& spline,
    double s
) noexcept {
    if (!spline.valid()) {
        return {nullptr, 0.0};
    }
    const double query = normalize_domain_s(s, spline.domain_length, spline.periodic);
    auto it = std::ranges::upper_bound(
        spline.segments,
        query,
        {},
        &CubicSpline1dSegment::s0
    );
    if (it != spline.segments.begin()) {
        --it;
    }
    const double tau = std::clamp(query - it->s0, 0.0, it->h);
    return {&(*it), tau};
}

// Solves a strictly diagonally dominant tridiagonal system in $O(m)$ via the Thomas algorithm.
template <typename ValueT>
[[nodiscard]] std::vector<ValueT> solve_tridiagonal(
    std::span<const double> sub,
    std::span<const double> diag,
    std::span<const double> sup,
    std::span<const ValueT> rhs,
    const ValueT& zero_value
) {
    const size_t m = diag.size();
    std::vector<ValueT> x(m, zero_value);
    if (m == 0) {
        return x;
    }

    std::vector<double> d(diag.begin(), diag.end());
    std::vector<ValueT> b(rhs.begin(), rhs.end());
    for (size_t i = 1; i < m; ++i) {
        const double w = sub[i] / d[i - 1];
        d[i] -= w * sup[i - 1];
        b[i] = b[i] - w * b[i - 1];
    }

    x[m - 1] = b[m - 1] / d[m - 1];
    for (size_t i = m - 1; i-- > 0;) {
        x[i] = (b[i] - sup[i] * x[i + 1]) / d[i];
    }
    return x;
}

// Solves a cyclic symmetric tridiagonal SPD system in $O(m)$ via Sherman-Morrison over `solve_tridiagonal`.
template <typename ValueT>
[[nodiscard]] std::vector<ValueT> solve_cyclic_tridiagonal(
    std::span<const double> sub,
    std::span<const double> diag,
    std::span<const double> sup,
    double corner,
    std::span<const ValueT> rhs,
    const ValueT& zero_value
) {
    const size_t m = diag.size();
    std::vector<ValueT> out(m, zero_value);
    if (m == 0) {
        return out;
    }

    const double gamma = -diag[0];
    std::vector<double> t_diag(diag.begin(), diag.end());
    t_diag[0] -= gamma;
    t_diag[m - 1] -= (corner * corner) / gamma;

    std::vector<double> u_sm(m, 0.0);
    u_sm[0] = gamma;
    u_sm[m - 1] = corner;

    const std::vector<double> z_vec = solve_tridiagonal<double>(sub, t_diag, sup, u_sm, 0.0);
    const std::vector<ValueT> y_vec = solve_tridiagonal<ValueT>(sub, t_diag, sup, rhs, zero_value);

    const double v_dot_z = z_vec[0] + (corner / gamma) * z_vec[m - 1];
    const ValueT v_dot_y = y_vec[0] + (corner / gamma) * y_vec[m - 1];
    const double sm_denom = 1.0 + v_dot_z;

    if (std::abs(sm_denom) > 1.0e-12) {
        const ValueT factor = v_dot_y / sm_denom;
        for (size_t k = 0; k < m; ++k) {
            out[k] = y_vec[k] - factor * z_vec[k];
        }
    }
    return out;
}

// Solves the $C^2$ cubic spline moment system for uniformly spaced scalar knot values in $O(n)$.
[[nodiscard]] Eigen::VectorXd solve_uniform_1d_cubic_moments(
    const Eigen::VectorXd& values,
    double h,
    bool periodic
) {
    const auto n = static_cast<size_t>(values.size());
    Eigen::VectorXd moments = Eigen::VectorXd::Zero(values.size());
    if (h <= MIN_KNOT_CHORD_M || n < 3) {
        return moments;
    }

    const double rhs_scale = 3.0 / h;
    if (periodic) {
        std::vector<double> sub(n, h);
        std::vector<double> diag(n, 4.0 * h);
        std::vector<double> sup(n, h);
        std::vector<double> rhs(n, 0.0);
        for (size_t k = 0; k < n; ++k) {
            const auto prev_k = static_cast<Eigen::Index>((k + n - 1) % n);
            const auto curr_k = static_cast<Eigen::Index>(k);
            const auto next_k = static_cast<Eigen::Index>((k + 1) % n);
            rhs[k] = rhs_scale * (values(next_k) - 2.0 * values(curr_k) + values(prev_k));
        }
        const std::vector<double> sol =
            solve_cyclic_tridiagonal<double>(sub, diag, sup, h, rhs, 0.0);
        for (size_t k = 0; k < n; ++k) {
            moments(static_cast<Eigen::Index>(k)) = std::isfinite(sol[k]) ? sol[k] : 0.0;
        }
        return moments;
    }

    const size_t m = n - 2;
    std::vector<double> sub(m, h);
    std::vector<double> diag(m, 4.0 * h);
    std::vector<double> sup(m, h);
    sub[0] = 0.0;
    sup[m - 1] = 0.0;
    std::vector<double> rhs(m, 0.0);
    for (size_t i = 0; i < m; ++i) {
        const auto k = static_cast<Eigen::Index>(i + 1);
        rhs[i] = rhs_scale * (values(k + 1) - 2.0 * values(k) + values(k - 1));
    }
    const std::vector<double> sol = solve_tridiagonal<double>(sub, diag, sup, rhs, 0.0);
    for (size_t i = 0; i < m; ++i) {
        moments(static_cast<Eigen::Index>(i + 1)) = std::isfinite(sol[i]) ? sol[i] : 0.0;
    }
    return moments;
}

// Adds a scalar stencil row $\alpha (\mathbf{c}^\top \mathbf{w})^2$ into the normal matrix A.
void add_second_diff_penalty(
    Eigen::MatrixXd& normal_mat,
    Eigen::Index idx_prev,
    Eigen::Index idx_curr,
    Eigen::Index idx_next,
    double weight
) noexcept {
    const std::array<Eigen::Index, 3> idx = {idx_prev, idx_curr, idx_next};
    const std::array<double, 3> coeff = {1.0, -2.0, 1.0};
    for (size_t a = 0; a < 3; ++a) {
        for (size_t b = 0; b < 3; ++b) {
            normal_mat(idx[a], idx[b]) += weight * coeff[a] * coeff[b];
        }
    }
}

// Computes the shortest arc-length distance between s_a and s_b on $[0, L]$ (wrapping if periodic).
[[nodiscard]] double arc_length_delta_m(
    double s_a,
    double s_b,
    double total_len_m,
    bool periodic
) noexcept {
    double diff = std::abs(s_a - s_b);
    if (periodic && total_len_m > MIN_KNOT_CHORD_M) {
        diff = std::min(diff, total_len_m - diff);
    }
    return diff;
}

} // namespace

double CubicSpline1d::eval(double s) const noexcept {
    const auto [seg, tau] = locate_1d_segment(*this, s);
    return (seg != nullptr) ? seg->poly.eval(tau) : 0.0;
}

double CubicSpline1d::deriv1(double s) const noexcept {
    const auto [seg, tau] = locate_1d_segment(*this, s);
    return (seg != nullptr) ? seg->poly.deriv1(tau) : 0.0;
}

double CubicSpline1d::deriv2(double s) const noexcept {
    const auto [seg, tau] = locate_1d_segment(*this, s);
    return (seg != nullptr) ? seg->poly.deriv2(tau) : 0.0;
}

CubicSpline1d fit_smoothing_cubic_spline_1d(
    double domain_length,
    bool periodic,
    std::span<const ScalarSample1d> observations,
    const SmoothingSpline1dConfig& config
) {
    CubicSpline1d spline;
    if (!std::isfinite(domain_length) || domain_length <= MIN_KNOT_CHORD_M) {
        return spline;
    }

    const double spacing = std::max(0.25, config.knot_spacing);
    const size_t min_k = std::max<size_t>(periodic ? 3 : 2, config.min_knots);
    const size_t max_k = std::max(min_k, config.max_knots);
    const size_t raw_intervals = static_cast<size_t>(std::llround(domain_length / spacing));
    const size_t num_knots = std::clamp(
        periodic ? raw_intervals : (raw_intervals + 1),
        min_k,
        max_k
    );
    const size_t num_segs = periodic ? num_knots : (num_knots - 1);
    const double h = domain_length / static_cast<double>(num_segs);

    const auto n = static_cast<Eigen::Index>(num_knots);
    Eigen::MatrixXd normal_mat = Eigen::MatrixXd::Zero(n, n);
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(n);

    // 1. Weak nominal prior $\lambda_{\text{prior}} \int (w(s) - w_{\text{nom}})^2 ds$ keeps the system SPD across empty gaps.
    const double prior_w = std::max(1.0e-5, config.prior_weight) * h;
    for (Eigen::Index k = 0; k < n; ++k) {
        const double end_scale = (!periodic && (k == 0 || k + 1 == n)) ? 0.5 : 1.0;
        const double diag_w = prior_w * end_scale;
        normal_mat(k, k) += diag_w;
        rhs(k) += diag_w * config.nominal_value;
    }

    // 2. Second-derivative smoothness penalty $\lambda_{\text{smooth}} \int (w''(s))^2 ds \approx \frac{\lambda}{h^3} \sum (\Delta^2 w_k)^2$.
    const double smooth_w = std::max(0.0, config.smoothness_weight) / (h * h * h);
    if (smooth_w > 0.0) {
        if (periodic) {
            for (Eigen::Index k = 0; k < n; ++k) {
                add_second_diff_penalty(
                    normal_mat,
                    (k + n - 1) % n,
                    k,
                    (k + 1) % n,
                    smooth_w
                );
            }
        } else {
            for (Eigen::Index k = 1; k + 1 < n; ++k) {
                add_second_diff_penalty(normal_mat, k - 1, k, k + 1, smooth_w);
            }
        }
    }

    // 3. Weighted piecewise-linear observation fidelity terms $\omega_i ((1-t)w_k + t w_{k+1} - y_i)^2$.
    for (const ScalarSample1d& obs : observations) {
        if (!std::isfinite(obs.s) || !std::isfinite(obs.value) ||
            !std::isfinite(obs.weight) || obs.weight <= 0.0) {
            continue;
        }
        const double s_norm = normalize_domain_s(obs.s, domain_length, periodic);
        const double f_idx = s_norm / h;
        const size_t seg_idx = std::min(
            num_segs - 1,
            static_cast<size_t>(std::floor(f_idx))
        );
        const double t = std::clamp(f_idx - static_cast<double>(seg_idx), 0.0, 1.0);
        const double c0 = 1.0 - t;
        const double c1 = t;

        const auto i0 = static_cast<Eigen::Index>(seg_idx);
        const auto i1 = static_cast<Eigen::Index>((seg_idx + 1) % num_knots);

        normal_mat(i0, i0) += obs.weight * c0 * c0;
        normal_mat(i0, i1) += obs.weight * c0 * c1;
        normal_mat(i1, i0) += obs.weight * c1 * c0;
        normal_mat(i1, i1) += obs.weight * c1 * c1;
        rhs(i0) += obs.weight * c0 * obs.value;
        rhs(i1) += obs.weight * c1 * obs.value;
    }

    Eigen::VectorXd knot_values = normal_mat.llt().solve(rhs);
    if (!knot_values.allFinite()) {
        knot_values = Eigen::VectorXd::Constant(n, config.nominal_value);
    }
    for (Eigen::Index k = 0; k < n; ++k) {
        knot_values(k) = std::clamp(knot_values(k), config.min_value, config.max_value);
    }

    const Eigen::VectorXd moments = solve_uniform_1d_cubic_moments(knot_values, h, periodic);

    spline.periodic = periodic;
    spline.domain_length = domain_length;
    spline.segments.reserve(num_segs);
    for (size_t k = 0; k < num_segs; ++k) {
        const auto i0 = static_cast<Eigen::Index>(k);
        const auto i1 = static_cast<Eigen::Index>((k + 1) % num_knots);
        spline.segments.push_back(CubicSpline1dSegment{
            .s0 = static_cast<double>(k) * h,
            .h = h,
            .poly = build_cubic_poly_from_moments(
                knot_values(i0),
                knot_values(i1),
                moments(i0),
                moments(i1),
                h
            )
        });
    }

    return spline;
}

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

SplineProjectionResult CubicSpline2d::project_point(
    const utils::Position2d& point,
    std::optional<utils::Length> s_hint,
    std::optional<utils::Length> max_hint_window
) const noexcept {
    SplineProjectionResult out;
    if (!this->valid()) {
        return out;
    }

    const Eigen::Vector2d p_m = utils::siValue(point);
    if (!p_m.allFinite()) {
        return out;
    }

    const double total_m = utils::siValue(this->total_arc_length);
    if (total_m <= MIN_KNOT_CHORD_M) {
        return out;
    }

    const bool use_window = s_hint.has_value() && max_hint_window.has_value();
    const double hint_m = use_window
        ? normalize_domain_s(utils::siValue(*s_hint), total_m, this->periodic)
        : 0.0;
    const double window_m = use_window ? std::max(0.5, utils::siValue(*max_hint_window)) : 0.0;

    // 1. Coarse nearest-sample search on precomputed uniform arc-length samples.
    double best_dist_sq = 1.0e30;
    double best_s_m = 0.0;
    bool found = false;

    const size_t n_samples = this->samples.size();
    if (use_window && n_samples >= 2) {
        const double ds_m = total_m / static_cast<double>(n_samples - 1);
        const auto center_idx = static_cast<int64_t>(std::llround(hint_m / std::max(1.0e-4, ds_m)));
        const auto half_span = static_cast<int64_t>(std::ceil(window_m / std::max(1.0e-4, ds_m))) + 1;
        const auto n_i64 = static_cast<int64_t>(n_samples);
        const auto wrap_count = static_cast<int64_t>(n_samples - 1);

        for (int64_t offset = -half_span; offset <= half_span; ++offset) {
            int64_t idx = center_idx + offset;
            if (this->periodic) {
                idx = ((idx % wrap_count) + wrap_count) % wrap_count;
            } else if (idx < 0 || idx >= n_i64) {
                continue;
            }
            const SplineSamplePoint& sp = this->samples[static_cast<size_t>(idx)];
            const double d_sq = (p_m - utils::siValue(sp.position)).squaredNorm();
            if (d_sq < best_dist_sq) {
                best_dist_sq = d_sq;
                best_s_m = utils::siValue(sp.arc_length);
                found = true;
            }
        }
    } else {
        for (const SplineSamplePoint& sp : this->samples) {
            const double d_sq = (p_m - utils::siValue(sp.position)).squaredNorm();
            if (d_sq < best_dist_sq) {
                best_dist_sq = d_sq;
                best_s_m = utils::siValue(sp.arc_length);
                found = true;
            }
        }
    }

    if (!found) {
        return out;
    }

    // 2. Local damped Newton-Raphson refinement minimizing $\frac{1}{2}\|\mathbf{S}(s) - \mathbf{p}\|^2$.
    double s_curr = best_s_m;
    SplineSamplePoint curr_sp = this->evaluate_at_arc_length(utils::length(s_curr));
    double curr_dist_sq = (utils::siValue(curr_sp.position) - p_m).squaredNorm();
    constexpr int32_t max_newton_iters = 4;
    constexpr double max_step_m = 0.50;
    for (int32_t iter = 0; iter < max_newton_iters; ++iter) {
        const Eigen::Vector2d s_pos = utils::siValue(curr_sp.position);
        const double psi = utils::siValue(curr_sp.heading);
        const double kappa = utils::siValue(curr_sp.curvature);
        const Eigen::Vector2d tangent(std::cos(psi), std::sin(psi));
        const Eigen::Vector2d left_normal(-tangent.y(), tangent.x());

        const Eigen::Vector2d diff = s_pos - p_m;
        const double grad = diff.dot(tangent);
        if (std::abs(grad) <= 1.0e-6) {
            break;
        }
        const double signed_lat = (p_m - s_pos).dot(left_normal);
        const double hess = std::max(0.25, 1.0 - kappa * signed_lat);
        const double step = std::clamp(-grad / hess, -max_step_m, max_step_m);

        const double s_next = normalize_domain_s(s_curr + step, total_m, this->periodic);
        if (use_window &&
            arc_length_delta_m(s_next, hint_m, total_m, this->periodic) > window_m) {
            break;
        }
        const SplineSamplePoint next_sp = this->evaluate_at_arc_length(utils::length(s_next));
        const double next_dist_sq = (utils::siValue(next_sp.position) - p_m).squaredNorm();
        if (next_dist_sq > curr_dist_sq + 1.0e-9) {
            break;
        }
        s_curr = s_next;
        curr_sp = next_sp;
        curr_dist_sq = next_dist_sq;
    }

    const Eigen::Vector2d final_pos = utils::siValue(curr_sp.position);
    const double psi = utils::siValue(curr_sp.heading);
    const Eigen::Vector2d left_normal(-std::sin(psi), std::cos(psi));
    const Eigen::Vector2d offset = p_m - final_pos;

    out.valid = true;
    out.arc_length = curr_sp.arc_length;
    out.closest_point = curr_sp.position;
    out.heading = curr_sp.heading;
    out.curvature = curr_sp.curvature;
    out.signed_lateral_offset = utils::length(offset.dot(left_normal));
    out.distance = utils::length(offset.norm());
    return out;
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

    // Solve symmetric tridiagonal SPD system for $M_k = \frac{1}{2} S''(u_k)$ in $O(m)$ via Thomas algorithm.
    std::vector<Eigen::Vector2d> moments(n_pts, Eigen::Vector2d::Zero());
    if (n_pts >= 3) {
        const size_t m = n_pts - 2;
        std::vector<double> sub(m, 0.0);
        std::vector<double> diag(m, 0.0);
        std::vector<double> sup(m, 0.0);
        std::vector<Eigen::Vector2d> rhs(m, Eigen::Vector2d::Zero());

        for (size_t i = 0; i < m; ++i) {
            const size_t k = i + 1;
            diag[i] = 2.0 * (h[k - 1] + h[k]);
            if (i > 0) {
                sub[i] = h[k - 1];
            }
            if (i + 1 < m) {
                sup[i] = h[k];
            }
            const Eigen::Vector2d diff_next =
                (cleaned.pts[k + 1] - cleaned.pts[k]) / h[k];
            const Eigen::Vector2d diff_prev =
                (cleaned.pts[k] - cleaned.pts[k - 1]) / h[k - 1];
            rhs[i] = 3.0 * (diff_next - diff_prev);
        }

        const std::vector<Eigen::Vector2d> sol =
            solve_tridiagonal<Eigen::Vector2d>(sub, diag, sup, rhs, Eigen::Vector2d::Zero());
        for (size_t i = 0; i < m; ++i) {
            if (sol[i].allFinite()) {
                moments[i + 1] = sol[i];
            }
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
        std::vector<utils::Position2d> fallback_pts;
        fallback_pts.reserve(m);
        for (const Eigen::Vector2d& p : cleaned.pts) {
            fallback_pts.push_back(utils::pos2d(p));
        }
        return fit_nonperiodic_cubic_spline(fallback_pts, cleaned.widths, sample_step);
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

    // Solve cyclic symmetric tridiagonal SPD system for $M_0, \dots, M_{m-1}$ in $O(m)$ via Sherman-Morrison:
    // $$ A = T + \mathbf{u}_{\text{sm}} \mathbf{v}_{\text{sm}}^\top, \quad \gamma = -d_0, \quad \mathbf{u}_{\text{sm}} = (\gamma, 0, \dots, 0, \alpha)^\top, \quad \mathbf{v}_{\text{sm}} = (1, 0, \dots, 0, \beta/\gamma)^\top $$
    std::vector<double> sub(m, 0.0);
    std::vector<double> diag(m, 0.0);
    std::vector<double> sup(m, 0.0);
    std::vector<Eigen::Vector2d> rhs(m, Eigen::Vector2d::Zero());
    for (size_t k = 0; k < m; ++k) {
        const size_t prev_k = (k + m - 1) % m;
        const size_t next_k = (k + 1) % m;
        diag[k] = 2.0 * (h[prev_k] + h[k]);
        sub[k] = h[prev_k];
        sup[k] = h[k];
        const Eigen::Vector2d diff_next =
            (cleaned.pts[next_k] - cleaned.pts[k]) / h[k];
        const Eigen::Vector2d diff_prev =
            (cleaned.pts[k] - cleaned.pts[prev_k]) / h[prev_k];
        rhs[k] = 3.0 * (diff_next - diff_prev);
    }

    const std::vector<Eigen::Vector2d> sol = solve_cyclic_tridiagonal<Eigen::Vector2d>(
        sub,
        diag,
        sup,
        h[m - 1],
        rhs,
        Eigen::Vector2d::Zero()
    );
    std::vector<Eigen::Vector2d> moments(m, Eigen::Vector2d::Zero());
    for (size_t k = 0; k < m; ++k) {
        if (sol[k].allFinite()) {
            moments[k] = sol[k];
        }
    }

    spline.segments.reserve(m);
    for (size_t k = 0; k < m; ++k) {
        const size_t next_k = (k + 1) % m;
        const Eigen::Vector2d& m0 = moments[k];
        const Eigen::Vector2d& m1 = moments[next_k];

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

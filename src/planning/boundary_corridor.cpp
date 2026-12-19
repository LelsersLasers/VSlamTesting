#include "planning/boundary_corridor.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <utility>

#include "planning/planning_math.hpp"

namespace planning {

namespace {

// Evaluates left/right half-widths at arc length s_m, interpolating the slope-enveloped corridor samples
// when available so analytical queries agree with `corridor.samples` around tight hairpins.
[[nodiscard]] std::pair<double, double> sample_enveloped_half_widths(
    const TrackBoundaryCorridor& corridor,
    double s_m,
    double domain_len_m
) noexcept {
    if (corridor.samples.size() >= 2 && domain_len_m > 1.0e-6) {
        double s_norm = s_m;
        if (corridor.periodic) {
            s_norm = std::fmod(s_norm, domain_len_m);
            if (s_norm < 0.0) {
                s_norm += domain_len_m;
            }
        } else {
            s_norm = std::clamp(s_norm, 0.0, domain_len_m);
        }

        const auto it = std::ranges::lower_bound(
            corridor.samples,
            s_norm,
            {},
            [](const CorridorSamplePoint& p) { return utils::siValue(p.arc_length); }
        );

        size_t i0 = 0;
        size_t i1 = 0;
        double alpha = 0.0;
        if (it == corridor.samples.begin()) {
            i0 = 0;
            i1 = 0;
        } else if (it == corridor.samples.end()) {
            i0 = corridor.samples.size() - 1;
            if (corridor.periodic) {
                i1 = 0;
                const double s0 = utils::siValue(corridor.samples[i0].arc_length);
                const double ds = domain_len_m - s0;
                alpha = (ds > 1.0e-9) ? std::clamp((s_norm - s0) / ds, 0.0, 1.0) : 0.0;
            } else {
                i1 = i0;
            }
        } else {
            i1 = static_cast<size_t>(std::distance(corridor.samples.begin(), it));
            i0 = i1 - 1;
            const double s0 = utils::siValue(corridor.samples[i0].arc_length);
            const double s1 = utils::siValue(corridor.samples[i1].arc_length);
            const double ds = s1 - s0;
            alpha = (ds > 1.0e-9) ? std::clamp((s_norm - s0) / ds, 0.0, 1.0) : 0.0;
        }

        const double wl = (1.0 - alpha) * utils::siValue(corridor.samples[i0].left_half_width) +
                          alpha * utils::siValue(corridor.samples[i1].left_half_width);
        const double wr = (1.0 - alpha) * utils::siValue(corridor.samples[i0].right_half_width) +
                          alpha * utils::siValue(corridor.samples[i1].right_half_width);
        return {wl, wr};
    }

    return {corridor.left_width_spline.eval(s_m), corridor.right_width_spline.eval(s_m)};
}

} // namespace

CorridorPointEvaluation TrackBoundaryCorridor::evaluate_at_arc_length(
    const CubicSpline2d& centerline,
    utils::Length s
) const noexcept {
    CorridorPointEvaluation eval;
    if (!centerline.valid() || !this->valid()) {
        return eval;
    }

    eval.centerline = centerline.evaluate_at_arc_length(s);
    const double s_m = utils::siValue(eval.centerline.arc_length);
    const double domain_len_m = utils::siValue(centerline.total_arc_length);
    const auto [raw_l, raw_r] = sample_enveloped_half_widths(*this, s_m, domain_len_m);
    eval.boundary = detail::make_corridor_sample(
        eval.centerline,
        raw_l,
        raw_r,
        this->min_curvature_clearance_ratio
    );
    return eval;
}

CorridorMarginQuery TrackBoundaryCorridor::query_point_margin(
    const CubicSpline2d& centerline,
    const utils::Position2d& pos
) const noexcept {
    CorridorMarginQuery q;
    if (!centerline.valid() || !this->valid()) {
        return q;
    }

    const SplineProjectionResult proj = centerline.project_point(pos);
    if (!proj.valid) {
        return q;
    }

    const double s_m = utils::siValue(proj.arc_length);
    const double domain_len_m = utils::siValue(centerline.total_arc_length);
    const auto [env_l, env_r] = sample_enveloped_half_widths(*this, s_m, domain_len_m);
    const double kappa = utils::siValue(proj.curvature);
    const double w_l = detail::clamp_half_width_for_curvature(
        env_l,
        kappa,
        +1.0,
        this->min_curvature_clearance_ratio
    );
    const double w_r = detail::clamp_half_width_for_curvature(
        env_r,
        kappa,
        -1.0,
        this->min_curvature_clearance_ratio
    );

    const double lat_m = utils::siValue(proj.signed_lateral_offset);
    const double margin_left = w_l - lat_m;
    const double margin_right = w_r + lat_m;

    q.valid = true;
    q.arc_length = proj.arc_length;
    q.signed_lateral_offset = proj.signed_lateral_offset;
    q.left_half_width = utils::length(w_l);
    q.right_half_width = utils::length(w_r);
    q.signed_margin = utils::length(std::min(margin_left, margin_right));
    return q;
}

bool TrackBoundaryCorridor::is_inside_corridor(
    const CubicSpline2d& centerline,
    const utils::Position2d& pos,
    utils::Length margin
) const noexcept {
    const CorridorMarginQuery q = this->query_point_margin(centerline, pos);
    return q.valid && (q.signed_margin >= margin);
}

} // namespace planning

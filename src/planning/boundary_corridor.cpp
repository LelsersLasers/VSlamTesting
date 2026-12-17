#include "planning/boundary_corridor.hpp"
#include "planning/track_reconstructor_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

#include <Eigen/Core>

namespace planning {

namespace {

inline constexpr double MIN_SAFE_HALF_WIDTH_M = 0.20;

// Clamps a rail half-width $w$ against centerline curvature $\kappa$ so the parallel offset curve
// never cusps or self-intersects ($1 - \sigma \kappa w \ge \epsilon$, where $\sigma = +1$ Left, $-1$ Right).
[[nodiscard]] double clamp_half_width_for_curvature(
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

// Enforces a smooth Lipschitz slope bound $|dw/ds| \le m_{\max}$ via a periodic-aware inward envelope.
// Because updates only take $\min(\cdot)$, the output strictly preserves the non-cusping curvature bound
// $1 - \sigma \kappa w \ge \epsilon$ while preventing sharp V-notches around local curvature peaks.
void apply_curvature_safe_slope_envelope(
    std::vector<double>& widths_m,
    std::span<const SplineSamplePoint> samples,
    double total_len_m,
    bool periodic,
    double max_width_slope = 0.35
) noexcept {
    const size_t n = widths_m.size();
    if (n < 2 || samples.size() != n) {
        return;
    }
    const size_t passes = periodic ? 2 : 1;
    const size_t seg_count = periodic ? n : (n - 1);
    for (size_t pass = 0; pass < passes; ++pass) {
        // Forward envelope propagation.
        for (size_t i = 0; i < seg_count; ++i) {
            const size_t next = (i + 1) % n;
            const double ds = (next > i)
                ? std::max(0.0, utils::siValue(samples[next].arc_length - samples[i].arc_length))
                : std::max(0.0, total_len_m - utils::siValue(samples[i].arc_length) +
                                    utils::siValue(samples[next].arc_length));
            widths_m[next] = std::min(widths_m[next], widths_m[i] + max_width_slope * ds);
        }
        // Backward envelope propagation.
        for (size_t k = seg_count; k-- > 0;) {
            const size_t i = k;
            const size_t next = (i + 1) % n;
            const double ds = (next > i)
                ? std::max(0.0, utils::siValue(samples[next].arc_length - samples[i].arc_length))
                : std::max(0.0, total_len_m - utils::siValue(samples[i].arc_length) +
                                    utils::siValue(samples[next].arc_length));
            widths_m[i] = std::min(widths_m[i], widths_m[next] + max_width_slope * ds);
        }
    }
}

// Evaluates $\mathbf{B}_L(s) = \mathbf{S}(s) + w_L(s)\,\mathbf{n}_L(s)$ and $\mathbf{B}_R(s) = \mathbf{S}(s) - w_R(s)\,\mathbf{n}_L(s)$.
[[nodiscard]] CorridorSamplePoint make_corridor_sample(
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

// Shortest arc-length distance between two stations on $[0, L]$ (wrapping modulo $L$ when periodic).
[[nodiscard]] double circular_arc_distance_m(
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

// Estimates a video frame timestamp for each centerline spline sample using the selected waypoints'
// boundary landmarks, enabling temporal anti-cross-leg gating on closely spaced track legs.
struct SampleFrameSchedule {
    std::vector<uint64_t> sample_frames{};
    uint64_t max_frame{0};
};

[[nodiscard]] SampleFrameSchedule build_sample_frame_schedule(
    std::span<const BoundaryCone> boundary_cones,
    std::span<const CenterlineWaypoint> selected_waypoints,
    const CubicSpline2d& centerline
) {
    SampleFrameSchedule sched;
    sched.sample_frames.assign(centerline.samples.size(), 0);
    if (selected_waypoints.empty() || centerline.samples.empty()) {
        return sched;
    }

    auto find_created_frame = [&](utils::LandmarkId id) -> uint64_t {
        for (const BoundaryCone& bc : boundary_cones) {
            if (bc.landmark_id == id) {
                return bc.created_frame;
            }
        }
        return 0;
    };

    struct AnchorFrame {
        double s_m{0.0};
        uint64_t frame{0};
    };
    std::vector<AnchorFrame> anchors;
    anchors.reserve(selected_waypoints.size());

    double cum_s_m = 0.0;
    const size_t n_wp = selected_waypoints.size();
    for (size_t k = 0; k < n_wp; ++k) {
        if (k > 0) {
            cum_s_m += (utils::siValue(selected_waypoints[k].position) -
                        utils::siValue(selected_waypoints[k - 1].position)).norm();
        }
        uint64_t f_est = 0;
        if (selected_waypoints[k].left_landmark_id.has_value()) {
            f_est = find_created_frame(*selected_waypoints[k].left_landmark_id);
        }
        if (selected_waypoints[k].right_landmark_id.has_value()) {
            const uint64_t f_r = find_created_frame(*selected_waypoints[k].right_landmark_id);
            f_est = (f_est > 0 && f_r > 0) ? std::min(f_est, f_r) : std::max(f_est, f_r);
        }
        if (f_est > 0) {
            anchors.push_back(AnchorFrame{.s_m = cum_s_m, .frame = f_est});
            sched.max_frame = std::max(sched.max_frame, f_est);
        }
    }

    if (anchors.empty()) {
        return sched;
    }

    // Map each centerline sample to the nearest monotonic waypoint anchor frame in $O(N + M)$.
    const double total_m = utils::siValue(centerline.total_arc_length);
    const double closing_seg_m = (centerline.periodic && n_wp >= 2)
        ? (utils::siValue(selected_waypoints.front().position) -
           utils::siValue(selected_waypoints.back().position)).norm()
        : 0.0;
    const double wp_span_m = std::max(1.0e-3, cum_s_m + closing_seg_m);
    const double scale = total_m / wp_span_m;

    size_t anchor_idx = 0;
    for (size_t i = 0; i < centerline.samples.size(); ++i) {
        const double s_m = utils::siValue(centerline.samples[i].arc_length);
        while (anchor_idx + 1 < anchors.size() &&
               anchors[anchor_idx + 1].s_m * scale <= s_m) {
            ++anchor_idx;
        }
        double best_ds = circular_arc_distance_m(
            s_m,
            anchors[anchor_idx].s_m * scale,
            total_m,
            centerline.periodic
        );
        uint64_t best_frame = anchors[anchor_idx].frame;
        if (anchor_idx + 1 < anchors.size()) {
            const double next_ds = circular_arc_distance_m(
                s_m,
                anchors[anchor_idx + 1].s_m * scale,
                total_m,
                centerline.periodic
            );
            if (next_ds < best_ds) {
                best_ds = next_ds;
                best_frame = anchors[anchor_idx + 1].frame;
            }
        }
        if (centerline.periodic && anchors.size() >= 2) {
            const double wrap_ds = circular_arc_distance_m(
                s_m,
                anchors.front().s_m * scale,
                total_m,
                true
            );
            if (wrap_ds < best_ds) {
                best_frame = anchors.front().frame;
            }
        }
        sched.sample_frames[i] = best_frame;
    }

    return sched;
}

// Projects a boundary cone onto centerline_spline, applying temporal anti-cross-leg gating when frame
// timestamps are available and rejecting open-track endpoint overshoots.
[[nodiscard]] SplineProjectionResult project_cone_to_centerline(
    const BoundaryCone& cone,
    const CubicSpline2d& centerline,
    const SampleFrameSchedule& frame_sched,
    const TrackReconstructorConfig& config
) noexcept {
    const Eigen::Vector2d p_c = utils::siValue(cone.position);
    const bool use_frame_gate =
        (cone.created_frame > 0) &&
        (cone.created_frame <= frame_sched.max_frame) &&
        (frame_sched.sample_frames.size() == centerline.samples.size());

    SplineProjectionResult proj;
    if (use_frame_gate) {
        double best_dist_sq = std::numeric_limits<double>::infinity();
        double best_s_m = 0.0;
        bool found = false;
        const size_t n_samp = centerline.samples.size();

        for (size_t i = 0; i < n_samp; i += 2) {
            const uint64_t seg_f = frame_sched.sample_frames[i];
            if (seg_f > 0) {
                const uint64_t d_create = (seg_f > cone.created_frame)
                    ? (seg_f - cone.created_frame)
                    : (cone.created_frame - seg_f);
                const size_t seam_margin = config.boundary_corridor.closing_seam_sample_margin;
                const bool near_closing_seam = centerline.periodic &&
                    (i <= seam_margin || i + seam_margin >= n_samp) &&
                    (cone.created_frame <= config.max_cross_leg_frame_gap ||
                     cone.created_frame + config.max_cross_leg_frame_gap >= frame_sched.max_frame);
                if (d_create > config.max_segment_projection_frame_gap && !near_closing_seam) {
                    continue;
                }
            }
            const double d_sq =
                (p_c - utils::siValue(centerline.samples[i].position)).squaredNorm();
            if (d_sq < best_dist_sq) {
                best_dist_sq = d_sq;
                best_s_m = utils::siValue(centerline.samples[i].arc_length);
                found = true;
            }
        }

        if (!found) {
            return SplineProjectionResult{};
        }
        proj = centerline.project_point(
            cone.position,
            utils::length(best_s_m),
            config.boundary_corridor.projection_hint_window
        );
    } else {
        proj = centerline.project_point(cone.position);
    }

    if (!proj.valid) {
        return proj;
    }

    // For open tracks, reject cones sitting significantly behind s=0 or ahead of s=L.
    if (!centerline.periodic) {
        const double psi = utils::siValue(proj.heading);
        const Eigen::Vector2d tangent(std::cos(psi), std::sin(psi));
        const double along_err = (p_c - utils::siValue(proj.closest_point)).dot(tangent);
        if (std::abs(along_err) >
            utils::siValue(config.boundary_corridor.max_endpoint_longitudinal_overshoot)) {
            proj.valid = false;
        }
    }

    return proj;
}

struct ProjectedRailCone {
    size_t boundary_cone_index{0};
    double station_s_m{0.0};
    double abs_lateral_m{0.0};
    double base_weight{1.0};
    bool is_outlier{false};
    double residual_m{0.0};
};

// Fits a single rail's 1D smoothing half-width spline using Huber-IRLS, flags interior/exterior
// outliers and near-duplicate reclassified cones, and performs a clean inlier refit.
struct RailFitOutput {
    CubicSpline1d width_spline{};
    std::vector<double> inlier_stations_m{};
    double rms_residual_m{0.0};
};

[[nodiscard]] RailFitOutput fit_rail_width_spline_irls(
    std::vector<ProjectedRailCone>& rail_cones,
    std::span<BoundaryCone> boundary_cones,
    double domain_length_m,
    bool periodic,
    double nominal_half_width_m,
    const BoundaryCorridorConfig& cfg
) {
    const SmoothingSpline1dConfig spline_cfg{
        .knot_spacing = utils::siValue(cfg.knot_spacing),
        .min_knots = cfg.min_knots,
        .max_knots = cfg.max_knots,
        .smoothness_weight = cfg.smoothness_weight,
        .prior_weight = cfg.prior_weight,
        .nominal_value = nominal_half_width_m,
        .min_value = utils::siValue(cfg.min_half_width),
        .max_value = utils::siValue(cfg.max_half_width)
    };

    const double min_interior_m = utils::siValue(cfg.min_interior_clearance);
    const double huber_delta_m = std::max(0.05, utils::siValue(cfg.huber_delta));
    const double outlier_thresh_m = std::max(0.15, utils::siValue(cfg.outlier_residual_threshold));

    // Pre-flag cones sitting deep inside the drivable corridor near the centerline.
    for (ProjectedRailCone& rc : rail_cones) {
        if (rc.abs_lateral_m < min_interior_m) {
            rc.is_outlier = true;
        }
    }

    // 1. Huber-IRLS passes over non-interior cones.
    std::vector<ScalarSample1d> obs;
    obs.reserve(rail_cones.size());

    CubicSpline1d width_spline;
    const uint32_t total_passes = 1u + cfg.irls_iterations;
    for (uint32_t pass = 0; pass < total_passes; ++pass) {
        obs.clear();
        for (const ProjectedRailCone& rc : rail_cones) {
            if (rc.is_outlier) {
                continue;
            }
            double w = rc.base_weight;
            if (pass > 0 && width_spline.valid()) {
                const double abs_res = std::abs(rc.abs_lateral_m - width_spline.eval(rc.station_s_m));
                if (abs_res > huber_delta_m) {
                    w *= (huber_delta_m / abs_res);
                }
            }
            obs.push_back(ScalarSample1d{
                .s = rc.station_s_m,
                .value = rc.abs_lateral_m,
                .weight = w
            });
        }
        width_spline = fit_smoothing_cubic_spline_1d(
            domain_length_m,
            periodic,
            obs,
            spline_cfg
        );
    }

    // 2. Evaluate signed residuals and flag residual outliers + near-duplicate reclassified cones.
    size_t inlier_count = 0;
    for (ProjectedRailCone& rc : rail_cones) {
        const double pred_w = width_spline.valid()
            ? width_spline.eval(rc.station_s_m)
            : nominal_half_width_m;
        rc.residual_m = rc.abs_lateral_m - pred_w;
        if (std::abs(rc.residual_m) > outlier_thresh_m) {
            rc.is_outlier = true;
        }
        if (!rc.is_outlier) {
            ++inlier_count;
        }
    }

    for (size_t i = 0; i < rail_cones.size(); ++i) {
        if (rail_cones[i].is_outlier) {
            continue;
        }
        const BoundaryCone& cand = boundary_cones[rail_cones[i].boundary_cone_index];
        if (!cand.color_reclassified) {
            continue;
        }
        for (size_t j = 0; j < rail_cones.size(); ++j) {
            if (i == j || rail_cones[j].is_outlier) {
                continue;
            }
            const BoundaryCone& other = boundary_cones[rail_cones[j].boundary_cone_index];
            if (other.color_reclassified) {
                continue;
            }
            if (utils::distance(cand.position, other.position) <
                cfg.duplicate_reclassified_radius) {
                rail_cones[i].is_outlier = true;
                --inlier_count;
                break;
            }
        }
    }

    // 3. Final clean refit using only accepted inliers (when at least 2 inliers exist).
    if (inlier_count >= 2) {
        obs.clear();
        for (const ProjectedRailCone& rc : rail_cones) {
            if (!rc.is_outlier) {
                obs.push_back(ScalarSample1d{
                    .s = rc.station_s_m,
                    .value = rc.abs_lateral_m,
                    .weight = rc.base_weight
                });
            }
        }
        width_spline = fit_smoothing_cubic_spline_1d(
            domain_length_m,
            periodic,
            obs,
            spline_cfg
        );
    }

    // 4. Recompute final residuals and RMS error over accepted inliers.
    RailFitOutput out;
    out.width_spline = std::move(width_spline);
    out.inlier_stations_m.reserve(inlier_count);
    double sum_sq = 0.0;
    for (ProjectedRailCone& rc : rail_cones) {
        const double pred_w = out.width_spline.valid()
            ? out.width_spline.eval(rc.station_s_m)
            : nominal_half_width_m;
        rc.residual_m = rc.abs_lateral_m - pred_w;
        if (!rc.is_outlier) {
            out.inlier_stations_m.push_back(rc.station_s_m);
            sum_sq += rc.residual_m * rc.residual_m;
        }
    }
    if (!out.inlier_stations_m.empty()) {
        out.rms_residual_m = std::sqrt(
            sum_sq / static_cast<double>(out.inlier_stations_m.size())
        );
    }

    return out;
}

// Computes the shortest arc-length distance from query_s_m to any sorted supporting cone station in $O(\log N)$.
[[nodiscard]] double nearest_station_distance_m(
    double query_s_m,
    std::span<const double> sorted_stations_m,
    double total_len_m,
    bool periodic
) noexcept {
    if (sorted_stations_m.empty()) {
        return total_len_m;
    }
    const auto it = std::ranges::lower_bound(sorted_stations_m, query_s_m);
    double best = std::numeric_limits<double>::infinity();
    if (it != sorted_stations_m.end()) {
        best = std::min(best, circular_arc_distance_m(query_s_m, *it, total_len_m, periodic));
    }
    if (it != sorted_stations_m.begin()) {
        best = std::min(best, circular_arc_distance_m(query_s_m, *std::prev(it), total_len_m, periodic));
    }
    if (periodic) {
        best = std::min(best, circular_arc_distance_m(query_s_m, sorted_stations_m.front(), total_len_m, true));
        best = std::min(best, circular_arc_distance_m(query_s_m, sorted_stations_m.back(), total_len_m, true));
    }
    return best;
}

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
    eval.boundary = make_corridor_sample(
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
    const double w_l = clamp_half_width_for_curvature(
        env_l,
        kappa,
        +1.0,
        this->min_curvature_clearance_ratio
    );
    const double w_r = clamp_half_width_for_curvature(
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

namespace detail {

BoundaryCorridorFitResult fit_boundary_corridor(
    std::span<BoundaryCone> boundary_cones,
    std::span<const CenterlineWaypoint> selected_waypoints,
    const CubicSpline2d& centerline_spline,
    utils::Length nominal_width,
    const TrackReconstructorConfig& config
) {
    BoundaryCorridorFitResult res;
    if (!centerline_spline.valid()) {
        return res;
    }

    const double domain_len_m = utils::siValue(centerline_spline.total_arc_length);
    const double nominal_half_w_m = std::clamp(
        0.5 * utils::siValue(nominal_width),
        utils::siValue(config.boundary_corridor.min_half_width),
        utils::siValue(config.boundary_corridor.max_half_width)
    );
    const BoundaryCorridorConfig& bc_cfg = config.boundary_corridor;
    const double max_corridor_half_w = std::max(
        utils::siValue(bc_cfg.min_corridor_association_half_width),
        bc_cfg.corridor_association_width_scale * utils::siValue(nominal_width)
    );

    const SampleFrameSchedule frame_sched = build_sample_frame_schedule(
        boundary_cones,
        selected_waypoints,
        centerline_spline
    );

    std::vector<ProjectedRailCone> left_proj;
    std::vector<ProjectedRailCone> right_proj;
    left_proj.reserve(boundary_cones.size());
    right_proj.reserve(boundary_cones.size());

    // 1. Project every candidate cone onto the smooth centerline spline.
    for (size_t i = 0; i < boundary_cones.size(); ++i) {
        BoundaryCone& bc = boundary_cones[i];
        const SplineProjectionResult proj = project_cone_to_centerline(
            bc,
            centerline_spline,
            frame_sched,
            config
        );
        if (!proj.valid) {
            continue;
        }

        const double dist_m = utils::siValue(proj.distance);
        const double signed_lat_m = utils::siValue(proj.signed_lateral_offset);
        if (dist_m > max_corridor_half_w) {
            continue;
        }

        bc.spline_station_s = proj.arc_length;

        // Resolve Unknown cones from their signed lateral offset relative to the smooth centerline.
        if (bc.assigned_side == BoundarySide::Unknown) {
            bc.assigned_side = (signed_lat_m >= 0.0)
                ? BoundarySide::Left
                : BoundarySide::Right;
            if (bc.assigned_side == BoundarySide::Left) {
                bc.left_probability =
                    std::max(bc.left_probability, bc_cfg.unknown_cone_resolved_probability);
                bc.right_probability = 1.0 - bc.left_probability;
            } else {
                bc.right_probability =
                    std::max(bc.right_probability, bc_cfg.unknown_cone_resolved_probability);
                bc.left_probability = 1.0 - bc.right_probability;
            }
            bc.color_reclassified =
                does_raw_color_conflict_with_side(bc.raw_color, bc.assigned_side);
        }

        // Compute base confidence weight for the smoothing spline fit.
        double base_w = 1.0;
        if (bc.color_reclassified) {
            base_w *= bc_cfg.reclassified_cone_fit_weight;
        }
        if (bc.is_local_extension) {
            base_w *= bc_cfg.local_extension_fit_weight;
        }

        // Cones whose assigned rail contradicts their geometric side beyond wrong_side_lateral_threshold are flagged as outliers.
        const double wrong_side_m = utils::siValue(bc_cfg.wrong_side_lateral_threshold);
        if (bc.assigned_side == BoundarySide::Left) {
            if (signed_lat_m < wrong_side_m) {
                bc.is_boundary_outlier = true;
                bc.lateral_residual = utils::length(signed_lat_m - nominal_half_w_m);
                res.outlier_cones.push_back(bc);
                continue;
            }
            left_proj.push_back(ProjectedRailCone{
                .boundary_cone_index = i,
                .station_s_m = utils::siValue(proj.arc_length),
                .abs_lateral_m = signed_lat_m,
                .base_weight = base_w
            });
        } else if (bc.assigned_side == BoundarySide::Right) {
            if (signed_lat_m > -wrong_side_m) {
                bc.is_boundary_outlier = true;
                bc.lateral_residual = utils::length(-signed_lat_m - nominal_half_w_m);
                res.outlier_cones.push_back(bc);
                continue;
            }
            right_proj.push_back(ProjectedRailCone{
                .boundary_cone_index = i,
                .station_s_m = utils::siValue(proj.arc_length),
                .abs_lateral_m = -signed_lat_m,
                .base_weight = base_w
            });
        }
    }

    std::ranges::sort(left_proj, {}, &ProjectedRailCone::station_s_m);
    std::ranges::sort(right_proj, {}, &ProjectedRailCone::station_s_m);

    // 2. Fit Huber-IRLS 1D smoothing half-width splines for both rails and reject outliers.
    const RailFitOutput left_fit = fit_rail_width_spline_irls(
        left_proj,
        boundary_cones,
        domain_len_m,
        centerline_spline.periodic,
        nominal_half_w_m,
        config.boundary_corridor
    );
    const RailFitOutput right_fit = fit_rail_width_spline_irls(
        right_proj,
        boundary_cones,
        domain_len_m,
        centerline_spline.periodic,
        nominal_half_w_m,
        config.boundary_corridor
    );

    auto collect_rail_cones = [&](const std::vector<ProjectedRailCone>& projected,
                                  std::vector<BoundaryCone>& out_rail) {
        out_rail.reserve(projected.size());
        for (const ProjectedRailCone& rc : projected) {
            BoundaryCone& bc = boundary_cones[rc.boundary_cone_index];
            bc.is_boundary_outlier = rc.is_outlier;
            bc.lateral_residual = utils::length(rc.residual_m);
            if (rc.is_outlier) {
                res.outlier_cones.push_back(bc);
            } else {
                out_rail.push_back(bc);
            }
        }
    };
    collect_rail_cones(left_proj, res.left_boundary);
    collect_rail_cones(right_proj, res.right_boundary);

    // 3. Populate TrackBoundaryCorridor samples and gap-bridging support metadata.
    res.corridor.periodic = centerline_spline.periodic;
    res.corridor.min_curvature_clearance_ratio =
        config.boundary_corridor.min_curvature_clearance_ratio;
    res.corridor.left_width_spline = left_fit.width_spline;
    res.corridor.right_width_spline = right_fit.width_spline;
    res.corridor.left_rms_residual = utils::length(left_fit.rms_residual_m);
    res.corridor.right_rms_residual = utils::length(right_fit.rms_residual_m);

    const double gap_thresh_m =
        utils::siValue(config.boundary_corridor.gap_bridge_support_threshold);
    const size_t n_samples = centerline_spline.samples.size();
    std::vector<double> safe_w_l(n_samples, nominal_half_w_m);
    std::vector<double> safe_w_r(n_samples, nominal_half_w_m);
    for (size_t i = 0; i < n_samples; ++i) {
        const SplineSamplePoint& sp = centerline_spline.samples[i];
        const double s_m = utils::siValue(sp.arc_length);
        const double raw_l = res.corridor.left_width_spline.valid()
            ? res.corridor.left_width_spline.eval(s_m)
            : nominal_half_w_m;
        const double raw_r = res.corridor.right_width_spline.valid()
            ? res.corridor.right_width_spline.eval(s_m)
            : nominal_half_w_m;
        const double kappa = utils::siValue(sp.curvature);
        safe_w_l[i] = clamp_half_width_for_curvature(
            raw_l,
            kappa,
            +1.0,
            config.boundary_corridor.min_curvature_clearance_ratio
        );
        safe_w_r[i] = clamp_half_width_for_curvature(
            raw_r,
            kappa,
            -1.0,
            config.boundary_corridor.min_curvature_clearance_ratio
        );
    }
    apply_curvature_safe_slope_envelope(
        safe_w_l,
        centerline_spline.samples,
        domain_len_m,
        centerline_spline.periodic,
        bc_cfg.max_width_slope
    );
    apply_curvature_safe_slope_envelope(
        safe_w_r,
        centerline_spline.samples,
        domain_len_m,
        centerline_spline.periodic,
        bc_cfg.max_width_slope
    );

    res.corridor.samples.reserve(n_samples);
    size_t bridged_sides = 0;
    for (size_t i = 0; i < n_samples; ++i) {
        const SplineSamplePoint& sp = centerline_spline.samples[i];
        const double s_m = utils::siValue(sp.arc_length);
        const double left_sup = nearest_station_distance_m(
            s_m,
            left_fit.inlier_stations_m,
            domain_len_m,
            centerline_spline.periodic
        );
        const double right_sup = nearest_station_distance_m(
            s_m,
            right_fit.inlier_stations_m,
            domain_len_m,
            centerline_spline.periodic
        );
        const CorridorSamplePoint csp = make_corridor_sample(
            sp,
            safe_w_l[i],
            safe_w_r[i],
            config.boundary_corridor.min_curvature_clearance_ratio,
            left_sup,
            right_sup,
            gap_thresh_m
        );
        if (csp.left_gap_bridged) {
            ++bridged_sides;
        }
        if (csp.right_gap_bridged) {
            ++bridged_sides;
        }
        res.corridor.samples.push_back(csp);
    }

    if (!res.corridor.samples.empty()) {
        res.corridor.bridged_boundary_fraction =
            static_cast<double>(bridged_sides) /
            static_cast<double>(2 * res.corridor.samples.size());
    }

    return res;
}

} // namespace detail
} // namespace planning

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "planning/cubic_spline.hpp"
#include "utils/quantities.hpp"

namespace planning {

// Tunable parameters for Frenet-coupled 1D smoothing boundary splines, Huber-IRLS outlier rejection,
// non-cusping inner-hairpin clamping, and missing-cone gap detection.
struct BoundaryCorridorConfig {
    utils::Length knot_spacing{utils::length(3.0)};
    size_t min_knots{4};
    size_t max_knots{64};
    double smoothness_weight{4.5};
    double prior_weight{0.05};

    utils::Length huber_delta{utils::length(0.35)};
    utils::Length outlier_residual_threshold{utils::length(0.75)};
    utils::Length min_interior_clearance{utils::length(0.55)};
    utils::Length min_half_width{utils::length(0.85)};
    utils::Length max_half_width{utils::length(3.80)};

    // Enforces $1 - \kappa(s)\,w_L(s) \ge \epsilon$ and $1 + \kappa(s)\,w_R(s) \ge \epsilon$
    // so inner boundary curves never cusp or self-intersect on tight hairpins.
    double min_curvature_clearance_ratio{0.25};
    double max_width_slope{0.35};

    // Arc-length distance to the nearest supporting inlier cone above which a rail sample is marked bridged.
    utils::Length gap_bridge_support_threshold{utils::length(5.5)};

    uint32_t irls_iterations{2};

    utils::Length max_endpoint_longitudinal_overshoot{utils::length(1.25)};
    utils::Length duplicate_reclassified_radius{utils::length(1.20)};
    utils::Length min_corridor_association_half_width{utils::length(3.8)};
    double corridor_association_width_scale{0.95};
    double unknown_cone_resolved_probability{0.72};
    double reclassified_cone_fit_weight{0.55};
    double local_extension_fit_weight{0.65};
    utils::Length wrong_side_lateral_threshold{utils::length(0.15)};
    utils::Length projection_hint_window{utils::length(1.5)};
    size_t closing_seam_sample_margin{6};
};

// Sampled left and right track boundary state at centerline arc length $s$.
struct CorridorSamplePoint {
    utils::Length arc_length{utils::length(0.0)};
    utils::Length left_half_width{utils::length(1.75)};
    utils::Length right_half_width{utils::length(1.75)};
    utils::Position2d left_position{utils::pos2d(0.0, 0.0)};
    utils::Position2d right_position{utils::pos2d(0.0, 0.0)};
    utils::Length left_support_distance{utils::length(0.0)};
    utils::Length right_support_distance{utils::length(0.0)};
    bool left_gap_bridged{false};
    bool right_gap_bridged{false};
};

// Joint analytical evaluation of the centerline spline and left/right boundary corridor at arc length $s$.
struct CorridorPointEvaluation {
    SplineSamplePoint centerline{};
    CorridorSamplePoint boundary{};
};

// Result of projecting an arbitrary 2D world point against the drivable track corridor.
struct CorridorMarginQuery {
    bool valid{false};
    utils::Length arc_length{utils::length(0.0)};
    utils::Length signed_lateral_offset{utils::length(0.0)};
    utils::Length left_half_width{utils::length(1.75)};
    utils::Length right_half_width{utils::length(1.75)};
    // Positive when strictly inside the left/right corridor boundaries, negative when outside.
    utils::Length signed_margin{utils::length(0.0)};
};

// Smooth $C^2$ Frenet-coupled track boundary corridor parameterized over centerline arc length $s$:
// $\mathbf{B}_L(s) = \mathbf{S}(s) + w_L(s)\,\mathbf{n}_L(s)$ and $\mathbf{B}_R(s) = \mathbf{S}(s) - w_R(s)\,\mathbf{n}_L(s)$.
struct TrackBoundaryCorridor {
    bool periodic{false};
    double min_curvature_clearance_ratio{0.25};
    CubicSpline1d left_width_spline{};
    CubicSpline1d right_width_spline{};
    std::vector<CorridorSamplePoint> samples{};

    utils::Length left_rms_residual{utils::length(0.0)};
    utils::Length right_rms_residual{utils::length(0.0)};
    double bridged_boundary_fraction{0.0};

    [[nodiscard]] constexpr bool valid() const noexcept {
        return this->left_width_spline.valid() &&
               this->right_width_spline.valid() &&
               !this->samples.empty();
    }

    // Analytically evaluates centerline and left/right boundary positions at arc length $s$.
    [[nodiscard]] CorridorPointEvaluation evaluate_at_arc_length(
        const CubicSpline2d& centerline,
        utils::Length s
    ) const noexcept;

    // Projects pos onto centerline and computes signed lateral clearance to the nearest boundary spline.
    [[nodiscard]] CorridorMarginQuery query_point_margin(
        const CubicSpline2d& centerline,
        const utils::Position2d& pos
    ) const noexcept;

    // Returns true if pos lies inside the drivable corridor with at least margin clearance from both edges.
    [[nodiscard]] bool is_inside_corridor(
        const CubicSpline2d& centerline,
        const utils::Position2d& pos,
        utils::Length margin = utils::length(0.0)
    ) const noexcept;
};

} // namespace planning

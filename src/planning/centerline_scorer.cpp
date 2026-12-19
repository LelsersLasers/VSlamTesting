#include "planning/centerline_scorer.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "planning/planning_math.hpp"

namespace planning::detail {

CenterlineScoreBreakdown score_oriented_gate_sequence(
    std::span<const size_t> og_indices,
    std::span<const OrientedGate> oriented_gates,
    std::span<const Eigen::Vector2d> cone_coords_m,
    bool is_closed,
    const TrackReconstructorConfig& config
) noexcept {
    CenterlineScoreBreakdown out;
    const size_t m = og_indices.size();
    if (m == 0) {
        return out;
    }

    double sum_width = 0.0;
    double sum_color = 0.0;
    for (size_t k = 0; k < m; ++k) {
        const OrientedGate& g = oriented_gates[og_indices[k]];
        sum_width += g.width_score;
        sum_color += g.color_score;
    }

    const CenterlineScoringConfig& sc = config.scoring;
    if (m == 1) {
        out.geometry_score = sc.single_gate_fallback_score;
        out.continuity_score = sc.single_gate_fallback_score;
        out.track_width_score = sum_width;
        out.color_score = sum_color;
        out.total_score = sc.single_gate_total_penalty * (
            config.geometry_score_weight * out.geometry_score +
            config.continuity_score_weight * out.continuity_score +
            config.track_width_score_weight * out.track_width_score +
            config.color_score_weight * out.color_score
        );
        return out;
    }

    const size_t num_steps = is_closed ? m : (m - 1);
    double sum_geom = 0.0;
    double sum_width_cont = 0.0;
    std::vector<Eigen::Vector2d> step_dirs;
    step_dirs.reserve(num_steps);

    const double nom_step_m = std::max(0.5, utils::siValue(config.nominal_gate_step_length));
    const double step_sigma_m = std::max(0.1, sc.step_regularization_sigma_scale * nom_step_m);
    const double inv_step_sigma_sq = 1.0 / (step_sigma_m * step_sigma_m);
    const double width_cont_var = std::max(1.0e-3, sc.width_continuity_variance_m2);

    for (size_t k = 0; k < num_steps; ++k) {
        const OrientedGate& g0 = oriented_gates[og_indices[k]];
        const OrientedGate& g1 = oriented_gates[og_indices[(k + 1) % m]];

        const Eigen::Vector2d delta = g1.midpoint_m - g0.midpoint_m;
        const double step_m = delta.norm();
        const Eigen::Vector2d dir = (step_m > 1.0e-6)
            ? Eigen::Vector2d(delta / step_m)
            : g0.forward_normal;
        step_dirs.push_back(dir);

        // Gate orthogonality: step direction $\mathbf{d}$ should align with both gate normals $\mathbf{n}_0, \mathbf{n}_1$.
        const double align0 = std::clamp(dir.dot(g0.forward_normal), 0.0, 1.0);
        const double align1 = std::clamp(dir.dot(g1.forward_normal), 0.0, 1.0);
        const double d_step = step_m - nom_step_m;
        const double step_reg = std::exp(-0.5 * d_step * d_step * inv_step_sigma_sq);

        // Also check that the left and right boundary steps advance cleanly without crossing.
        const Eigen::Vector2d& l0 = cone_coords_m[g0.left_cone];
        const Eigen::Vector2d& l1 = cone_coords_m[g1.left_cone];
        const Eigen::Vector2d& r0 = cone_coords_m[g0.right_cone];
        const Eigen::Vector2d& r1 = cone_coords_m[g1.right_cone];
        const double rail_penalty =
            segments_strictly_intersect(l0, l1, r0, r1) ? sc.crossing_rail_penalty : 1.0;

        sum_geom += rail_penalty * (
            sc.geom_align0_weight * align0 +
            sc.geom_align1_weight * align1 +
            sc.geom_step_reg_weight * step_reg
        );

        const double dw = std::abs(g1.width_m - g0.width_m);
        sum_width_cont += std::exp(-0.5 * (dw * dw) / width_cont_var);
    }

    const size_t num_turns = is_closed ? m : (m >= 3 ? (m - 2) : 0);
    double sum_cont = 0.0;
    if (num_turns == 0) {
        sum_cont = sc.two_gate_continuity_fallback;
    } else {
        const double max_dpsi = std::max(0.2, utils::siValue(config.max_step_heading_change));
        for (size_t k = 0; k < num_turns; ++k) {
            const Eigen::Vector2d& d0 = step_dirs[k];
            const Eigen::Vector2d& d1 = step_dirs[(k + 1) % num_steps];
            const double cos_turn = std::clamp(d0.dot(d1), -1.0, 1.0);
            const double dpsi = std::acos(cos_turn);
            const double norm_turn = dpsi / max_dpsi;
            sum_cont += std::exp(-sc.turn_continuity_decay * norm_turn * norm_turn);
        }
        sum_cont /= static_cast<double>(num_turns);
    }

    out.geometry_score = sum_geom / static_cast<double>(num_steps);
    out.continuity_score = sum_cont;
    const double w_prox = sc.width_score_proximity_weight;
    out.track_width_score =
        w_prox * (sum_width / static_cast<double>(m)) +
        (1.0 - w_prox) * (sum_width_cont / static_cast<double>(num_steps));
    out.color_score = sum_color / static_cast<double>(m);

    const double quality =
        config.geometry_score_weight * out.geometry_score +
        config.continuity_score_weight * out.continuity_score +
        config.track_width_score_weight * out.track_width_score +
        config.color_score_weight * out.color_score;

    // Reward comprehensive track coverage while keeping score normalized and interpretable.
    const double cov_sat = std::max(0.5, sc.coverage_saturation_gates);
    const double coverage_factor = 1.0 - std::exp(-static_cast<double>(m) / cov_sat);
    const double loop_bonus = is_closed ? sc.closed_loop_score_bonus : 1.0;
    out.total_score = quality * coverage_factor * loop_bonus;
    return out;
}

CenterlineCandidate build_candidate_from_oriented_gates(
    std::span<const size_t> og_indices,
    std::span<const OrientedGate> oriented_gates,
    std::span<const CrossTrackEdge> gates,
    std::span<const Eigen::Vector2d> cone_coords_m,
    bool is_closed_loop,
    const TrackReconstructorConfig& config
) {
    CenterlineCandidate cand;
    cand.is_closed_loop = is_closed_loop;
    cand.cross_track_edge_indices.reserve(og_indices.size());
    cand.waypoints.reserve(og_indices.size());

    double arc_m = 0.0;
    for (size_t k = 0; k < og_indices.size(); ++k) {
        const OrientedGate& og = oriented_gates[og_indices[k]];
        const CrossTrackEdge& edge = gates[og.gate_idx];
        cand.cross_track_edge_indices.push_back(og.gate_idx);

        const bool u_is_left = (og.left_cone == edge.cone_u);
        cand.waypoints.push_back(CenterlineWaypoint{
            .position = edge.midpoint,
            .track_width = edge.width,
            .left_landmark_id = u_is_left ? edge.landmark_u : edge.landmark_v,
            .right_landmark_id = u_is_left ? edge.landmark_v : edge.landmark_u,
            .left_cone_position = u_is_left ? edge.pos_u : edge.pos_v,
            .right_cone_position = u_is_left ? edge.pos_v : edge.pos_u,
            .is_virtual_bridge = false
        });

        if (k > 0) {
            arc_m += (og.midpoint_m - oriented_gates[og_indices[k - 1]].midpoint_m).norm();
        }
    }
    if (is_closed_loop && og_indices.size() >= 3) {
        arc_m += (oriented_gates[og_indices.front()].midpoint_m -
                  oriented_gates[og_indices.back()].midpoint_m).norm();
    }

    cand.arc_length = utils::length(arc_m);
    cand.score = score_oriented_gate_sequence(
        og_indices,
        oriented_gates,
        cone_coords_m,
        is_closed_loop,
        config
    );
    return cand;
}

bool verify_closed_loop_gate_sequence(
    std::span<const size_t> og_indices,
    std::span<const OrientedGate> oriented_gates,
    bool slam_lap_completed,
    bool has_trajectory,
    const TrackReconstructorConfig& config
) noexcept {
    if (og_indices.size() < config.min_closed_loop_gates) {
        return false;
    }

    // When running online with a partial vehicle trajectory that has NOT completed a lap yet,
    // do not prematurely close the loop before LoopCloser verifies lap completion.
    if (has_trajectory && !slam_lap_completed) {
        return false;
    }

    const Eigen::Vector2d& start_mid = oriented_gates[og_indices.front()].midpoint_m;
    const Eigen::Vector2d& end_mid = oriented_gates[og_indices.back()].midpoint_m;

    double arc_m = 0.0;
    double max_exc_m = 0.0;
    for (size_t k = 0; k < og_indices.size(); ++k) {
        const Eigen::Vector2d& pt = oriented_gates[og_indices[k]].midpoint_m;
        max_exc_m = std::max(max_exc_m, (pt - start_mid).norm());
        if (k > 0) {
            arc_m += (pt - oriented_gates[og_indices[k - 1]].midpoint_m).norm();
        }
    }

    const CenterlineSearchHeuristicConfig& sh = config.search;
    const double gap_m = (start_mid - end_mid).norm();
    const double total_arc_m = arc_m + gap_m;
    const double max_allowed_gap_m = (slam_lap_completed && has_trajectory)
        ? std::max(
              utils::siValue(sh.slam_closed_max_gate_gap),
              utils::siValue(config.max_loop_closure_gate_gap)
          )
        : utils::siValue(config.max_loop_closure_gate_gap);
    if (total_arc_m < utils::siValue(config.min_closed_loop_arc_length) ||
        max_exc_m < utils::siValue(config.min_closed_loop_excursion) ||
        gap_m > max_allowed_gap_m) {
        return false;
    }

    const Eigen::Vector2d& n_start = oriented_gates[og_indices.front()].forward_normal;
    const Eigen::Vector2d& n_end = oriented_gates[og_indices.back()].forward_normal;
    const double min_cos = (slam_lap_completed && has_trajectory)
        ? std::cos(utils::siValue(sh.slam_closed_max_heading_diff))
        : std::cos(utils::siValue(config.max_loop_closure_heading_diff));
    if (n_start.dot(n_end) < min_cos) {
        return false;
    }

    if (gap_m > 0.25) {
        const Eigen::Vector2d close_dir = (start_mid - end_mid) / gap_m;
        const double min_close_dot = (slam_lap_completed && has_trajectory)
            ? sh.slam_closed_min_close_dot
            : sh.map_only_min_close_dot;
        if (close_dir.dot(n_end) < min_close_dot || close_dir.dot(n_start) < min_close_dot) {
            return false;
        }
    }

    return true;
}

} // namespace planning::detail

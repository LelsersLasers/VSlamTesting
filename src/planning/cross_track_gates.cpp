#include "planning/cross_track_gates.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "planning/planning_math.hpp"

namespace planning::detail {

namespace {

// Builds O(G) triangle-indexed adjacency lists between CrossTrackEdges sharing a Delaunay triangle.
// Each triangle has at most 3 edges, so each triangle contributes at most 3 adjacent gate pairs.
[[nodiscard]] std::vector<std::vector<size_t>> build_delaunay_gate_adjacency(
    const DelaunayMesh& mesh,
    std::span<const CrossTrackEdge> gates
) {
    struct TriGateSlots {
        std::array<size_t, 3> gates{0, 0, 0};
        uint8_t count{0};
    };

    std::vector<TriGateSlots> tri_to_gates(mesh.triangles.size());
    auto attach_gate = [&](std::optional<size_t> tri_opt, size_t gate_idx) {
        if (!tri_opt.has_value() || *tri_opt >= tri_to_gates.size()) {
            return;
        }
        TriGateSlots& slot = tri_to_gates[*tri_opt];
        if (slot.count < 3) {
            slot.gates[slot.count++] = gate_idx;
        }
    };

    for (size_t g_idx = 0; g_idx < gates.size(); ++g_idx) {
        const DelaunayEdge& de = mesh.edges[gates[g_idx].edge_index];
        attach_gate(de.tri_a, g_idx);
        attach_gate(de.tri_b, g_idx);
    }

    std::vector<std::vector<size_t>> neighbors(gates.size());
    for (const TriGateSlots& slot : tri_to_gates) {
        for (uint8_t a = 0; a < slot.count; ++a) {
            const size_t gi = slot.gates[a];
            for (uint8_t b = static_cast<uint8_t>(a + 1); b < slot.count; ++b) {
                const size_t gj = slot.gates[b];
                if (!std::ranges::contains(neighbors[gi], gj)) {
                    neighbors[gi].push_back(gj);
                }
                if (!std::ranges::contains(neighbors[gj], gi)) {
                    neighbors[gj].push_back(gi);
                }
            }
        }
    }
    return neighbors;
}

} // namespace

utils::Length estimate_nominal_track_width(
    const DelaunayMesh& mesh,
    std::span<const BoundaryCone> cones,
    const TrackReconstructorConfig& config
) {
    const double min_w = utils::siValue(config.min_track_width);
    const double max_w = utils::siValue(config.max_track_width);

    std::vector<double> cross_widths_m;
    cross_widths_m.reserve(mesh.edges.size());
    for (const DelaunayEdge& edge : mesh.edges) {
        const double w_m = utils::siValue(edge.length);
        if (w_m < min_w || w_m > max_w) {
            continue;
        }
        const BoundaryCone& cu = cones[edge.u];
        const BoundaryCone& cv = cones[edge.v];
        const double cross_prob =
            cu.left_probability * cv.right_probability +
            cu.right_probability * cv.left_probability;
        if (cross_prob >= config.classifier.nominal_width_min_cross_prob) {
            cross_widths_m.push_back(w_m);
        }
    }

    if (cross_widths_m.size() < config.classifier.nominal_width_min_edges) {
        return config.nominal_track_width;
    }

    std::ranges::sort(cross_widths_m);
    const double median_w = cross_widths_m[cross_widths_m.size() / 2];
    return utils::length(std::clamp(
        median_w,
        utils::siValue(config.classifier.nominal_width_clamp_min),
        utils::siValue(config.classifier.nominal_width_clamp_max)
    ));
}

std::vector<CrossTrackEdge> extract_plausible_cross_track_edges(
    const DelaunayMesh& mesh,
    std::span<const BoundaryCone> cones,
    utils::Length nominal_width,
    bool slam_lap_completed,
    const TrackReconstructorConfig& config
) {
    const double min_w = utils::siValue(config.min_track_width);
    const double max_w = utils::siValue(config.max_track_width);
    const double nom_w = utils::siValue(nominal_width);
    const double sig_w = std::max(0.25, utils::siValue(config.track_width_sigma));

    std::vector<CrossTrackEdge> gates;
    gates.reserve(mesh.edges.size());

    for (size_t e_idx = 0; e_idx < mesh.edges.size(); ++e_idx) {
        const DelaunayEdge& de = mesh.edges[e_idx];
        const double w_m = utils::siValue(de.length);
        if (w_m < min_w || w_m > max_w) {
            continue;
        }

        const BoundaryCone& cu = cones[de.u];
        const BoundaryCone& cv = cones[de.v];

        // Reject longitudinal same-rail edges connecting two non-reclassified cones with matching known raw colors.
        if (!cu.color_reclassified && !cv.color_reclassified &&
            cu.raw_color != utils::ConeColor::Unknown &&
            cu.raw_color == cv.raw_color &&
            (cu.raw_color == utils::ConeColor::Blue ||
             cu.raw_color == utils::ConeColor::Yellow)) {
            continue;
        }

        // Reject cross-leg edges connecting cones observed on disjoint passes.
        if (cu.created_frame > 0 && cv.created_frame > 0) {
            const uint64_t latest_start = std::max(cu.created_frame, cv.created_frame);
            const uint64_t earliest_end = std::min(
                std::max(cu.created_frame, cu.last_observed_frame),
                std::max(cv.created_frame, cv.last_observed_frame)
            );
            const uint64_t frame_gap = (latest_start > earliest_end) ? (latest_start - earliest_end) : 0;
            const bool start_zone_wrap =
                slam_lap_completed &&
                (std::min(cu.created_frame, cv.created_frame) <= config.pass1_entry_window_frames);
            if (frame_gap > config.max_cross_leg_frame_gap && !start_zone_wrap) {
                continue;
            }
        }

        const Eigen::Vector2d pu = utils::siValue(cu.position);
        const Eigen::Vector2d pv = utils::siValue(cv.position);
        const Eigen::Vector2d diff = pu - pv;
        const double norm_d = diff.norm();
        if (norm_d <= 1.0e-6) {
            continue;
        }

        // When u is Left and v is Right, the forward unit normal $\mathbf{n}_{v \to u}$ is $\frac{1}{w}(y_u - y_v, -(x_u - x_v))^\top$.
        const Eigen::Vector2d n_u_left(diff.y() / norm_d, -diff.x() / norm_d);

        const double z_w = (w_m - nom_w) / sig_w;
        const double width_score = std::exp(-0.5 * z_w * z_w);

        // Soft color compatibility scores in $[0, 1]$ for both traversal orientations.
        const double color_u_left =
            0.5 * (cu.left_probability + cv.right_probability);
        const double color_v_left =
            0.5 * (cv.left_probability + cu.right_probability);

        gates.push_back(CrossTrackEdge{
            .edge_index = e_idx,
            .cone_u = de.u,
            .cone_v = de.v,
            .landmark_u = cu.landmark_id,
            .landmark_v = cv.landmark_id,
            .pos_u = cu.position,
            .pos_v = cv.position,
            .midpoint = de.midpoint,
            .width = de.length,
            .forward_normal_u_left = n_u_left,
            .width_score = width_score,
            .color_score_u_left = color_u_left,
            .color_score_v_left = color_v_left
        });
    }

    return gates;
}

std::vector<OrientedGate> build_oriented_gates(
    std::span<const CrossTrackEdge> gates
) {
    std::vector<OrientedGate> oriented_gates;
    oriented_gates.reserve(gates.size() * 2);
    for (size_t g_idx = 0; g_idx < gates.size(); ++g_idx) {
        const CrossTrackEdge& e = gates[g_idx];
        const Eigen::Vector2d mid_m = utils::siValue(e.midpoint);
        const double w_m = utils::siValue(e.width);

        oriented_gates.push_back(OrientedGate{
            .gate_idx = g_idx,
            .left_cone = e.cone_u,
            .right_cone = e.cone_v,
            .midpoint_m = mid_m,
            .forward_normal = e.forward_normal_u_left,
            .width_m = w_m,
            .width_score = e.width_score,
            .color_score = e.color_score_u_left
        });
        oriented_gates.push_back(OrientedGate{
            .gate_idx = g_idx,
            .left_cone = e.cone_v,
            .right_cone = e.cone_u,
            .midpoint_m = mid_m,
            .forward_normal = -e.forward_normal_u_left,
            .width_m = w_m,
            .width_score = e.width_score,
            .color_score = e.color_score_v_left
        });
    }
    return oriented_gates;
}

std::vector<std::vector<size_t>> build_gate_transition_graph(
    const DelaunayMesh& mesh,
    std::span<const CrossTrackEdge> gates,
    std::span<const OrientedGate> oriented_gates,
    std::span<const Eigen::Vector2d> cone_coords_m,
    const TrackReconstructorConfig& config
) {
    const std::vector<std::vector<size_t>> delaunay_neighbors =
        build_delaunay_gate_adjacency(mesh, gates);

    const size_t n_og = oriented_gates.size();
    std::vector<std::vector<size_t>> transitions(n_og);
    const double min_step_m = utils::siValue(config.min_gate_step_length);
    const double max_step_m = utils::siValue(config.max_gate_step_length);
    const double min_step_sq = min_step_m * min_step_m;
    const double max_step_sq = max_step_m * max_step_m;
    const double min_normal_cos = std::cos(utils::siValue(config.max_gate_normal_misalignment));
    const double min_turn_cos = std::cos(utils::siValue(config.max_step_heading_change));
    const CenterlineSearchHeuristicConfig& sh = config.search;

    struct TransitionCandidate {
        size_t target_og{0};
        double priority{0.0};
    };
    std::vector<TransitionCandidate> local_cands;
    local_cands.reserve(16);

    for (size_t a = 0; a < n_og; ++a) {
        const OrientedGate& ga = oriented_gates[a];
        local_cands.clear();
        const auto& del_adj = delaunay_neighbors[ga.gate_idx];

        for (size_t b = 0; b < n_og; ++b) {
            const OrientedGate& gb = oriented_gates[b];
            if (ga.gate_idx == gb.gate_idx) {
                continue;
            }

            // Prevent left/right boundary cross-over if sharing a vertex.
            if (ga.left_cone == gb.right_cone || ga.right_cone == gb.left_cone) {
                continue;
            }

            const Eigen::Vector2d delta = gb.midpoint_m - ga.midpoint_m;
            const double dist_sq = delta.squaredNorm();
            if (dist_sq < min_step_sq || dist_sq > max_step_sq) {
                continue;
            }
            const double dist_m = std::sqrt(dist_sq);

            const Eigen::Vector2d step_dir = delta / dist_m;
            const double align_a = step_dir.dot(ga.forward_normal);
            const double align_b = step_dir.dot(gb.forward_normal);
            if (align_a < min_normal_cos ||
                align_b < min_normal_cos ||
                ga.forward_normal.dot(gb.forward_normal) < min_turn_cos) {
                continue;
            }

            // Reject if left and right boundary segments strictly cross.
            if (segments_strictly_intersect(
                    cone_coords_m[ga.left_cone],
                    cone_coords_m[gb.left_cone],
                    cone_coords_m[ga.right_cone],
                    cone_coords_m[gb.right_cone]
                )) {
                continue;
            }

            const bool is_del_adj = std::ranges::contains(del_adj, gb.gate_idx);
            const double prio =
                (is_del_adj ? sh.transition_delaunay_bonus : 0.0) +
                sh.transition_align_weight * (align_a + align_b) +
                sh.transition_quality_weight * (gb.color_score + gb.width_score) -
                sh.transition_distance_penalty_per_m * dist_m;
            local_cands.push_back(TransitionCandidate{
                .target_og = b,
                .priority = prio
            });
        }

        std::ranges::sort(
            local_cands,
            [](const TransitionCandidate& lhs, const TransitionCandidate& rhs) {
                return lhs.priority > rhs.priority;
            }
        );
        const size_t keep = std::min<size_t>(
            std::max<size_t>(1, sh.max_transitions_per_gate),
            local_cands.size()
        );
        transitions[a].reserve(keep);
        for (size_t k = 0; k < keep; ++k) {
            transitions[a].push_back(local_cands[k].target_og);
        }
    }

    return transitions;
}

} // namespace planning::detail

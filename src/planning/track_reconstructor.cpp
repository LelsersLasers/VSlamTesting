#include "planning/track_reconstructor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numbers>
#include <numeric>
#include <unordered_set>
#include <utility>

#include "geometry/frames.hpp"

namespace planning {

namespace {

inline constexpr double PROB_EPS = 1.0e-4;

// Clamps a probability $p \in [\epsilon, 1 - \epsilon]$ and returns its log-odds $\ln\frac{p}{1 - p}$.
[[nodiscard]] double logit(double p) noexcept {
    const double clamped = std::clamp(p, PROB_EPS, 1.0 - PROB_EPS);
    return std::log(clamped / (1.0 - clamped));
}

// Logistic sigmoid $\sigma(z) = \frac{1}{1 + e^{-z}}$.
[[nodiscard]] double sigmoid(double z) noexcept {
    return 1.0 / (1.0 + std::exp(-std::clamp(z, -20.0, 20.0)));
}

// Returns true if raw_color is a lateral boundary color (Blue or Yellow) that conflicts with side.
[[nodiscard]] constexpr bool does_raw_color_conflict_with_side(
    perception::ConeColor raw_color,
    BoundarySide side
) noexcept {
    if (side == BoundarySide::Left && raw_color == perception::ConeColor::Yellow) {
        return true;
    }
    if (side == BoundarySide::Right && raw_color == perception::ConeColor::Blue) {
        return true;
    }
    return false;
}

// Computes raw color-based Left boundary probability $P_{\text{color}}(\text{Left})$ from a landmark's ColorEvidence.
[[nodiscard]] double compute_color_left_probability(
    const mapping::GlobalLandmark& lm,
    const TrackReconstructorConfig& config
) noexcept {
    const double w_blue = std::max(0.0, lm.color_evidence[0]);
    const double w_yellow = std::max(0.0, lm.color_evidence[1]);
    const double total_by = w_blue + w_yellow;

    if (total_by > 1.0e-3) {
        const double alpha = std::max(0.01, config.color_dirichlet_prior);
        return (w_blue + alpha) / (total_by + 2.0 * alpha);
    }

    switch (lm.color) {
        case perception::ConeColor::Blue:
            return config.default_color_confidence;
        case perception::ConeColor::Yellow:
            return 1.0 - config.default_color_confidence;
        case perception::ConeColor::Orange:
        case perception::ConeColor::BigOrange:
        case perception::ConeColor::Unknown:
            return 0.5;
    }
    return 0.5;
}

// Computes spatial position-based Left boundary probability $P_{\text{pos}}(\text{Left})$ from local observation
// history and/or the nearest vehicle trajectory pose when the vehicle is longitudinally close ($|x_v| \le 4.5\text{ m}$).
// Distant lookahead observations ($x_v > 4.5\text{ m}$) are excluded because upcoming track curvature shifts
// both rails laterally by $\Delta y \approx x_v^2 / (2 R)$.
[[nodiscard]] std::optional<double> compute_position_left_probability(
    const mapping::GlobalLandmark& lm,
    std::span<const odometry::TrajectoryNode> trajectory,
    const TrackReconstructorConfig& config
) noexcept {
    const double lat_scale_m = std::max(0.15, utils::siValue(config.trajectory_lateral_scale));
    constexpr double max_reliable_longitudinal_m = 4.5;

    // 1. Check direct vehicle-frame observation history for close-range passes ($0.2\text{ m} \le x_v \le 4.5\text{ m}$).
    if (!lm.observation_history.empty()) {
        double sum_y_m = 0.0;
        double sum_w = 0.0;
        for (const auto& rec : lm.observation_history) {
            const double x_v = utils::siValue(utils::x(rec.local_observation.position));
            const double y_v = utils::siValue(utils::y(rec.local_observation.position));
            if (std::isfinite(x_v) &&
                std::isfinite(y_v) &&
                x_v >= 0.2 &&
                x_v <= max_reliable_longitudinal_m &&
                std::abs(y_v) <= 4.5) {
                const double w = 1.0 / (1.0 + 0.35 * x_v * x_v);
                sum_y_m += w * y_v;
                sum_w += w;
            }
        }
        if (sum_w > 1.0e-6) {
            return sigmoid((sum_y_m / sum_w) / lat_scale_m);
        }
    }

    // 2. Project relative to the longitudinally closest trajectory pose if trajectory is available.
    if (trajectory.empty()) {
        return std::nullopt;
    }

    const double max_dist_m = utils::siValue(config.max_trajectory_association_dist);
    double best_score = 1.0e30;
    double best_y_v = 0.0;
    bool found_close_pose = false;

    for (const odometry::TrajectoryNode& node : trajectory) {
        if (lm.created_frame > 0 && node.frame_index > lm.created_frame + 90) {
            continue;
        }
        const utils::Position2d local_pt =
            node.world_from_vehicle.inverse_transform_point(lm.position);
        const double x_v = utils::siValue(utils::x(local_pt));
        const double y_v = utils::siValue(utils::y(local_pt));
        if (std::abs(x_v) > max_reliable_longitudinal_m || std::abs(y_v) > max_dist_m) {
            continue;
        }
        // Favor poses where the cone is almost directly abeam ($|x_v|$ small).
        const double score = 2.0 * x_v * x_v + 0.5 * y_v * y_v;
        if (score < best_score) {
            best_score = score;
            best_y_v = y_v;
            found_close_pose = true;
        }
    }

    if (!found_close_pose) {
        return std::nullopt;
    }

    return sigmoid(best_y_v / lat_scale_m);
}

// Evaluates local 2D rail-and-gate neighborhood geometry around cone_idx to estimate $P_{\text{neigh}}(\text{Left})$.
// This resolves Unknown/Orange gate cones and detects misclassified Blue/Yellow cones even without a trajectory.
[[nodiscard]] std::optional<double> compute_neighborhood_left_probability(
    size_t cone_idx,
    std::span<const Eigen::Vector2d> coords_m,
    std::span<const double> raw_color_left_probs,
    std::span<const std::optional<double>> pos_left_probs
) noexcept {
    const size_t n = coords_m.size();
    if (n < 4) {
        return std::nullopt;
    }

    const Eigen::Vector2d& p_i = coords_m[cone_idx];

    // Collect nearby cones within rail/cross-track neighborhood [0.8m, 6.8m].
    struct Neighbor {
        size_t idx{0};
        Eigen::Vector2d rel{Eigen::Vector2d::Zero()};
        double dist{0.0};
        double prior_left{0.5};
    };

    std::vector<Neighbor> neighbors;
    neighbors.reserve(12);
    for (size_t j = 0; j < n; ++j) {
        if (j == cone_idx) {
            continue;
        }
        const Eigen::Vector2d rel = coords_m[j] - p_i;
        const double dist = rel.norm();
        if (dist < 0.75 || dist > 6.80) {
            continue;
        }
        double prior = raw_color_left_probs[j];
        if (pos_left_probs[j].has_value()) {
            prior = sigmoid(0.6 * logit(prior) + 0.6 * logit(*pos_left_probs[j]));
        }
        neighbors.push_back(Neighbor{
            .idx = j,
            .rel = rel,
            .dist = dist,
            .prior_left = prior
        });
    }

    if (neighbors.size() < 2) {
        return std::nullopt;
    }

    // Look for a collinear rail pair (a, b) on the same rail as cone_idx:
    // either cone_idx is between a and b ($\mathbf{p}_a \to \mathbf{p}_i \to \mathbf{p}_b$)
    // or cone_idx is an endpoint followed by a then b ($\mathbf{p}_i \to \mathbf{p}_a \to \mathbf{p}_b$).
    double best_rail_quality = -1.0;
    double best_left_prob = 0.5;

    for (size_t ia = 0; ia < neighbors.size(); ++ia) {
        for (size_t ib = ia + 1; ib < neighbors.size(); ++ib) {
            const Neighbor& na = neighbors[ia];
            const Neighbor& nb = neighbors[ib];

            Eigen::Vector2d rail_axis = Eigen::Vector2d::Zero();
            double cos_collinear = -1.0;

            // Case 1: Interior cone ($\mathbf{p}_a \to \mathbf{p}_i \to \mathbf{p}_b$).
            if (na.dist <= 5.5 && nb.dist <= 5.5) {
                const Eigen::Vector2d d1 = (-na.rel) / na.dist;
                const Eigen::Vector2d d2 = nb.rel / nb.dist;
                const double c = d1.dot(d2);
                if (c > cos_collinear) {
                    cos_collinear = c;
                    rail_axis = (d1 + d2).normalized();
                }
            }

            // Case 2: Endpoint cone ($\mathbf{p}_i \to \mathbf{p}_{\text{near}} \to \mathbf{p}_{\text{far}}$).
            const Neighbor& n_near = (na.dist <= nb.dist) ? na : nb;
            const Neighbor& n_far = (na.dist <= nb.dist) ? nb : na;
            const Eigen::Vector2d step_12 = n_far.rel - n_near.rel;
            const double dist_12 = step_12.norm();
            if (n_near.dist <= 4.8 && dist_12 >= 0.8 && dist_12 <= 4.8) {
                const Eigen::Vector2d d1 = n_near.rel / n_near.dist;
                const Eigen::Vector2d d2 = step_12 / dist_12;
                const double c = d1.dot(d2);
                if (c > cos_collinear) {
                    cos_collinear = c;
                    rail_axis = (d1 + d2).normalized();
                }
            }

            if (cos_collinear < 0.72) {
                continue;
            }

            // Collect opposite-rail cones laterally across from the rail axis at width [2.0m, 6.2m].
            double sum_opp_left = 0.0;
            double sum_opp_w = 0.0;
            double best_perp = 0.0;
            for (size_t ic = 0; ic < neighbors.size(); ++ic) {
                if (ic == ia || ic == ib) {
                    continue;
                }
                const Neighbor& nc = neighbors[ic];
                const double lat_dist = std::abs(
                    nc.rel.x() * (-rail_axis.y()) + nc.rel.y() * rail_axis.x()
                );
                if (lat_dist < 2.0 || lat_dist > 5.8) {
                    continue;
                }
                const double along_frac = std::abs(nc.rel.dot(rail_axis)) / nc.dist;
                if (along_frac > 0.78) {
                    continue;
                }
                const double w = 1.0 - 0.5 * along_frac;
                sum_opp_left += w * nc.prior_left;
                sum_opp_w += w;
                best_perp = std::max(best_perp, 1.0 - along_frac);
            }

            if (sum_opp_w <= 1.0e-6) {
                continue;
            }

            const double rail_mean_left = 0.5 * (na.prior_left + nb.prior_left);
            const double opp_mean_left = sum_opp_left / sum_opp_w;
            const double contrast = std::abs(rail_mean_left - opp_mean_left);
            const double quality = cos_collinear * (0.3 + best_perp) * (0.35 + contrast);

            if (quality > best_rail_quality && contrast > 0.14) {
                best_rail_quality = quality;
                best_left_prob = std::clamp(
                    0.62 * rail_mean_left + 0.38 * (1.0 - opp_mean_left),
                    0.08,
                    0.92
                );
            }
        }
    }

    if (best_rail_quality > 0.0) {
        return best_left_prob;
    }
    return std::nullopt;
}

// Estimates the nominal track width from high-confidence Blue-Yellow Delaunay edges.
[[nodiscard]] utils::Length estimate_nominal_track_width(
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
        if (cross_prob >= 0.58) {
            cross_widths_m.push_back(w_m);
        }
    }

    if (cross_widths_m.size() < 3) {
        return config.nominal_track_width;
    }

    std::ranges::sort(cross_widths_m);
    const double median_w = cross_widths_m[cross_widths_m.size() / 2];
    return utils::length(std::clamp(median_w, 2.50, 4.80));
}

// Extracts all Delaunay edges within $[w_{\min}, w_{\max}]$ as candidate cross-track gates.
[[nodiscard]] std::vector<CrossTrackEdge> extract_plausible_cross_track_edges(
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

        // Reject cross-leg edges connecting cones observed on disjoint passes (> 120 frames apart).
        if (cu.created_frame > 0 && cv.created_frame > 0) {
            const uint64_t latest_start = std::max(cu.created_frame, cv.created_frame);
            const uint64_t earliest_end = std::min(
                std::max(cu.created_frame, cu.last_observed_frame),
                std::max(cv.created_frame, cv.last_observed_frame)
            );
            const uint64_t frame_gap = (latest_start > earliest_end) ? (latest_start - earliest_end) : 0;
            const bool start_zone_wrap =
                slam_lap_completed && (std::min(cu.created_frame, cv.created_frame) <= 90);
            if (frame_gap > 120 && !start_zone_wrap) {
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

// Directed cross-track gate node corresponding to a CrossTrackEdge traversed with a chosen left/right orientation.
struct OrientedGate {
    size_t gate_idx{0};
    size_t left_cone{0};
    size_t right_cone{0};
    Eigen::Vector2d midpoint_m{Eigen::Vector2d::Zero()};
    Eigen::Vector2d forward_normal{Eigen::Vector2d::UnitX()};
    double width_m{3.5};
    double width_score{1.0};
    double color_score{0.5};
};

// Returns true if segments $(a, b)$ and $(c, d)$ strictly intersect in their interiors.
[[nodiscard]] bool segments_strictly_intersect(
    const Eigen::Vector2d& a,
    const Eigen::Vector2d& b,
    const Eigen::Vector2d& c,
    const Eigen::Vector2d& d
) noexcept {
    auto cross2 = [](const Eigen::Vector2d& u, const Eigen::Vector2d& v) {
        return u.x() * v.y() - u.y() * v.x();
    };
    const Eigen::Vector2d ab = b - a;
    const Eigen::Vector2d cd = d - c;
    const double d1 = cross2(ab, c - a);
    const double d2 = cross2(ab, d - a);
    const double d3 = cross2(cd, a - c);
    const double d4 = cross2(cd, b - c);
    return (d1 * d2 < -1.0e-7) && (d3 * d4 < -1.0e-7);
}

// Evaluates the 4-component CenterlineScoreBreakdown for an ordered sequence of OrientedGates.
[[nodiscard]] CenterlineScoreBreakdown score_oriented_gate_sequence(
    std::span<const size_t> og_indices,
    std::span<const OrientedGate> oriented_gates,
    std::span<const Eigen::Vector2d> cone_coords_m,
    bool is_closed,
    double reference_arc_m,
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

    if (m == 1) {
        out.geometry_score = 0.5;
        out.continuity_score = 0.5;
        out.track_width_score = sum_width;
        out.color_score = sum_color;
        out.total_score = 0.15 * (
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
    double total_arc_m = 0.0;
    std::vector<Eigen::Vector2d> step_dirs;
    step_dirs.reserve(num_steps);
    std::vector<double> step_lens;
    step_lens.reserve(num_steps);

    const double nom_step_m = std::max(0.5, utils::siValue(config.nominal_gate_step_length));

    for (size_t k = 0; k < num_steps; ++k) {
        const OrientedGate& g0 = oriented_gates[og_indices[k]];
        const OrientedGate& g1 = oriented_gates[og_indices[(k + 1) % m]];

        const Eigen::Vector2d delta = g1.midpoint_m - g0.midpoint_m;
        const double step_m = delta.norm();
        total_arc_m += step_m;
        const Eigen::Vector2d dir = (step_m > 1.0e-6)
            ? (delta / step_m)
            : g0.forward_normal;
        step_dirs.push_back(dir);
        step_lens.push_back(step_m);

        // Gate orthogonality: step direction $\mathbf{d}$ should align with both gate normals $\mathbf{n}_0, \mathbf{n}_1$.
        const double align0 = std::clamp(dir.dot(g0.forward_normal), 0.0, 1.0);
        const double align1 = std::clamp(dir.dot(g1.forward_normal), 0.0, 1.0);
        const double step_reg = std::exp(
            -0.5 * std::pow((step_m - nom_step_m) / (1.4 * nom_step_m), 2.0)
        );

        // Also check that the left and right boundary steps advance cleanly without crossing.
        const Eigen::Vector2d& l0 = cone_coords_m[g0.left_cone];
        const Eigen::Vector2d& l1 = cone_coords_m[g1.left_cone];
        const Eigen::Vector2d& r0 = cone_coords_m[g0.right_cone];
        const Eigen::Vector2d& r1 = cone_coords_m[g1.right_cone];
        const double rail_penalty = segments_strictly_intersect(l0, l1, r0, r1) ? 0.25 : 1.0;

        sum_geom += rail_penalty * (0.42 * align0 + 0.42 * align1 + 0.16 * step_reg);

        const double dw = std::abs(g1.width_m - g0.width_m);
        sum_width_cont += std::exp(-0.5 * (dw * dw) / 1.2);
    }

    const size_t num_turns = is_closed ? m : (m >= 3 ? (m - 2) : 0);
    double sum_cont = 0.0;
    if (num_turns == 0) {
        sum_cont = 0.85;
    } else {
        const double max_dpsi = std::max(0.2, utils::siValue(config.max_step_heading_change));
        for (size_t k = 0; k < num_turns; ++k) {
            const Eigen::Vector2d& d0 = step_dirs[k];
            const Eigen::Vector2d& d1 = step_dirs[(k + 1) % num_steps];
            const double cos_turn = std::clamp(d0.dot(d1), -1.0, 1.0);
            const double dpsi = std::acos(cos_turn);
            const double norm_turn = dpsi / max_dpsi;
            sum_cont += std::exp(-0.85 * norm_turn * norm_turn);
        }
        sum_cont /= static_cast<double>(num_turns);
    }

    out.geometry_score = sum_geom / static_cast<double>(num_steps);
    out.continuity_score = sum_cont;
    out.track_width_score =
        0.65 * (sum_width / static_cast<double>(m)) +
        0.35 * (sum_width_cont / static_cast<double>(num_steps));
    out.color_score = sum_color / static_cast<double>(m);

    const double quality =
        config.geometry_score_weight * out.geometry_score +
        config.continuity_score_weight * out.continuity_score +
        config.track_width_score_weight * out.track_width_score +
        config.color_score_weight * out.color_score;

    // Reward comprehensive track coverage while keeping score normalized and interpretable.
    const double coverage_factor = 1.0 - std::exp(-static_cast<double>(m) / 5.0);
    const double loop_bonus = is_closed ? 1.06 : 1.0;
    (void)reference_arc_m;
    out.total_score = quality * coverage_factor * loop_bonus;
    return out;
}

// Converts a sequence of OrientedGate indices into a CenterlineCandidate with waypoints and arc length.
[[nodiscard]] CenterlineCandidate build_candidate_from_oriented_gates(
    std::span<const size_t> og_indices,
    std::span<const OrientedGate> oriented_gates,
    std::span<const CrossTrackEdge> gates,
    std::span<const Eigen::Vector2d> cone_coords_m,
    bool is_closed_loop,
    double reference_arc_m,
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
        reference_arc_m,
        config
    );
    return cand;
}

struct SingleLapTrajectory {
    std::vector<geometry::Pose2d> poses{};
    std::vector<uint64_t> frames{};
};

// Extracts the single-lap prefix of the vehicle trajectory (stopping at first_lap_completion_frame
// or when the trajectory returns to the start zone after a full-lap excursion).
[[nodiscard]] SingleLapTrajectory extract_single_lap_trajectory_poses(
    std::span<const odometry::TrajectoryNode> trajectory,
    const loop_closure::LoopClosureResult& loop_closure,
    const TrackReconstructorConfig& config
) {
    SingleLapTrajectory out;
    if (trajectory.empty()) {
        return out;
    }

    const std::optional<uint64_t> lap1_end_frame =
        loop_closure.diagnostics.first_lap_completion_frame;

    out.poses.reserve(trajectory.size());
    out.frames.reserve(trajectory.size());
    const Eigen::Vector2d start_xy = utils::siValue(trajectory.front().world_from_vehicle.translation);
    const double start_yaw = utils::siValue(trajectory.front().world_from_vehicle.yaw);
    const Eigen::Vector2d start_dir(std::cos(start_yaw), std::sin(start_yaw));
    double cum_arc_m = 0.0;
    double max_excursion_m = 0.0;
    const double min_lap_arc_m = utils::siValue(config.min_closed_loop_arc_length);
    const double min_excursion_m = utils::siValue(config.min_closed_loop_excursion);

    for (size_t i = 0; i < trajectory.size(); ++i) {
        const odometry::TrajectoryNode& node = trajectory[i];
        out.poses.push_back(node.world_from_vehicle);
        out.frames.push_back(node.frame_index);

        if (lap1_end_frame.has_value() && node.frame_index >= *lap1_end_frame) {
            break;
        }

        const Eigen::Vector2d xy = utils::siValue(node.world_from_vehicle.translation);
        if (i > 0) {
            const Eigen::Vector2d prev_xy =
                utils::siValue(trajectory[i - 1].world_from_vehicle.translation);
            cum_arc_m += (xy - prev_xy).norm();
        }
        const double exc_m = (xy - start_xy).norm();
        max_excursion_m = std::max(max_excursion_m, exc_m);

        // Stop as soon as the vehicle returns to and crosses the start line after a full lap excursion.
        if (cum_arc_m >= min_lap_arc_m &&
            max_excursion_m >= min_excursion_m &&
            exc_m <= 5.5 &&
            (xy - start_xy).dot(start_dir) >= -0.20) {
            break;
        }
    }
    return out;
}

// Builds a trajectory-corridor-ordered sequence of OrientedGate indices when a vehicle trajectory is available,
// and extends forward through Delaunay-connected gates ahead of the current vehicle pose on partial laps.
[[nodiscard]] std::vector<size_t> build_trajectory_guided_gate_sequence(
    std::span<const OrientedGate> oriented_gates,
    std::span<const CrossTrackEdge> gates,
    std::span<const BoundaryCone> cones,
    std::span<const std::vector<size_t>> transitions,
    std::span<const geometry::Pose2d> single_lap_poses,
    std::span<const uint64_t> single_lap_frames,
    bool slam_lap_completed,
    const TrackReconstructorConfig& config
) {
    if (single_lap_poses.size() < 2 || oriented_gates.empty()) {
        return {};
    }

    // Precompute cumulative arc length along single_lap_poses.
    std::vector<double> pose_s(single_lap_poses.size(), 0.0);
    for (size_t i = 1; i < single_lap_poses.size(); ++i) {
        const Eigen::Vector2d p0 = utils::siValue(single_lap_poses[i - 1].translation);
        const Eigen::Vector2d p1 = utils::siValue(single_lap_poses[i].translation);
        pose_s[i] = pose_s[i - 1] + (p1 - p0).norm();
    }

    struct MatchedGate {
        size_t og_idx{0};
        size_t edge_idx{0};
        double station_s{0.0};
        double quality{0.0};
    };

    const double max_corridor_dist_m = 4.8;
    const size_t last_pose_idx = single_lap_poses.size() - 1;
    const Eigen::Vector2d last_t_w = utils::siValue(single_lap_poses[last_pose_idx].translation);
    const double last_yaw_rad = utils::siValue(single_lap_poses[last_pose_idx].yaw);
    const Eigen::Vector2d last_heading(std::cos(last_yaw_rad), std::sin(last_yaw_rad));
    const Eigen::Vector2d last_left_normal(-last_heading.y(), last_heading.x());

    std::vector<MatchedGate> matched;
    matched.reserve(gates.size());

    for (size_t e_idx = 0; e_idx < gates.size(); ++e_idx) {
        const Eigen::Vector2d mid = utils::siValue(gates[e_idx].midpoint);
        const Eigen::Vector2d pu = utils::siValue(gates[e_idx].pos_u);
        const Eigen::Vector2d pv = utils::siValue(gates[e_idx].pos_v);
        const BoundaryCone& cu = cones[gates[e_idx].cone_u];
        const BoundaryCone& cv = cones[gates[e_idx].cone_v];
        const uint64_t gate_created_frame = (cu.created_frame > 0 && cv.created_frame > 0)
            ? std::min(cu.created_frame, cv.created_frame)
            : std::max(cu.created_frame, cv.created_frame);
        const uint64_t lap1_max_frame = single_lap_frames.empty() ? 0 : single_lap_frames.back();

        double best_dist_sq = max_corridor_dist_m * max_corridor_dist_m;
        size_t best_pose_idx = single_lap_poses.size();

        for (size_t p_idx = 0; p_idx < single_lap_poses.size(); ++p_idx) {
            if (p_idx < single_lap_frames.size() &&
                single_lap_frames[p_idx] > 0 &&
                gate_created_frame > 0 &&
                gate_created_frame <= lap1_max_frame) {
                const uint64_t pf = single_lap_frames[p_idx];
                const uint64_t d_create = (pf > gate_created_frame)
                    ? (pf - gate_created_frame)
                    : (gate_created_frame - pf);
                if (d_create > 120) {
                    continue;
                }
            }
            const Eigen::Vector2d t_w = utils::siValue(single_lap_poses[p_idx].translation);
            const double d_sq = (mid - t_w).squaredNorm();
            if (d_sq < best_dist_sq) {
                best_dist_sq = d_sq;
                best_pose_idx = p_idx;
            }
        }

        // Also match gates visible ahead of the current vehicle pose on partial tracks.
        bool is_forward_lookahead = false;
        if (best_pose_idx >= single_lap_poses.size() && !slam_lap_completed) {
            const Eigen::Vector2d rel_last = mid - last_t_w;
            const double fwd_m = rel_last.dot(last_heading);
            const double lat_m = std::abs(rel_last.dot(last_left_normal));
            if (fwd_m >= 0.0 && fwd_m <= 16.0 && lat_m <= 7.0) {
                best_pose_idx = last_pose_idx;
                is_forward_lookahead = true;
            }
        }

        if (best_pose_idx >= single_lap_poses.size()) {
            continue;
        }

        const double yaw_rad = utils::siValue(single_lap_poses[best_pose_idx].yaw);
        Eigen::Vector2d heading_dir(std::cos(yaw_rad), std::sin(yaw_rad));
        const Eigen::Vector2d t_w = utils::siValue(single_lap_poses[best_pose_idx].translation);

        // For gates ahead of the current pose around a bend, blend vehicle heading with chord direction.
        if (is_forward_lookahead ||
            (best_pose_idx == last_pose_idx && (mid - t_w).dot(heading_dir) > 2.5)) {
            const Eigen::Vector2d chord = mid - t_w;
            const double chord_len = chord.norm();
            if (chord_len > 1.0) {
                heading_dir = (0.45 * heading_dir + 0.55 * (chord / chord_len)).normalized();
            }
        }

        // Pick the orientation whose forward_normal aligns with heading_dir.
        const size_t og0 = 2 * e_idx;
        const size_t og1 = 2 * e_idx + 1;
        const double dot0 = oriented_gates[og0].forward_normal.dot(heading_dir);
        const size_t chosen_og = (dot0 >= 0.0) ? og0 : og1;
        const OrientedGate& og = oriented_gates[chosen_og];

        const double align = og.forward_normal.dot(heading_dir);
        const double min_align = is_forward_lookahead
            ? 0.15
            : std::cos(utils::siValue(config.max_gate_normal_misalignment));
        if (align < min_align) {
            continue;
        }

        // Verify that the left cone is on the left side of the right cone relative to heading_dir.
        const Eigen::Vector2d left_normal(-heading_dir.y(), heading_dir.x());
        const Eigen::Vector2d& p_left = (og.left_cone == gates[e_idx].cone_u) ? pu : pv;
        const Eigen::Vector2d& p_right = (og.left_cone == gates[e_idx].cone_u) ? pv : pu;
        if ((p_left - p_right).dot(left_normal) < 0.35) {
            continue;
        }

        const double station = (best_pose_idx == last_pose_idx && (mid - t_w).dot(last_heading) > 0.0)
            ? (pose_s[last_pose_idx] + (mid - t_w).norm())
            : (pose_s[best_pose_idx] + (mid - t_w).dot(heading_dir));
        const double q = align * (0.5 * og.width_score + 0.5 * og.color_score);
        matched.push_back(MatchedGate{
            .og_idx = chosen_og,
            .edge_idx = e_idx,
            .station_s = station,
            .quality = q
        });
    }

    if (matched.empty()) {
        return {};
    }

    std::ranges::sort(matched, [](const MatchedGate& a, const MatchedGate& b) {
        return a.station_s < b.station_s;
    });

    // Greedily filter out redundant overlapping gates while never blocking forward station progress.
    std::vector<size_t> sequence;
    sequence.reserve(matched.size() + 8);
    const double min_step_m = std::max(0.45, utils::siValue(config.min_gate_step_length));
    double last_station_s = -1.0e30;
    double last_quality = -1.0e30;

    for (const MatchedGate& mg : matched) {
        if (sequence.empty()) {
            sequence.push_back(mg.og_idx);
            last_station_s = mg.station_s;
            last_quality = mg.quality;
            continue;
        }
        const OrientedGate& prev_og = oriented_gates[sequence.back()];
        const OrientedGate& curr_og = oriented_gates[mg.og_idx];
        const Eigen::Vector2d delta = curr_og.midpoint_m - prev_og.midpoint_m;
        const double dist_m = delta.norm();
        const double ds = mg.station_s - last_station_s;

        if (dist_m < min_step_m || ds < min_step_m * 0.65) {
            if (mg.quality > last_quality) {
                sequence.back() = mg.og_idx;
                last_station_s = mg.station_s;
                last_quality = mg.quality;
            }
            continue;
        }
        // Only reject local backward jitter within a short station window; always allow forward station progress.
        if (ds < 2.5 && delta.dot(prev_og.forward_normal) < -0.10) {
            continue;
        }
        // Avoid left/right cross-over on adjacent gates.
        if (dist_m < 8.0 &&
            (prev_og.left_cone == curr_og.right_cone || prev_og.right_cone == curr_og.left_cone)) {
            continue;
        }
        sequence.push_back(mg.og_idx);
        last_station_s = mg.station_s;
        last_quality = mg.quality;
    }

    // Extend forward from sequence.back() along Delaunay transitions for gates curving ahead of the vehicle.
    if (!slam_lap_completed && !sequence.empty()) {
        for (size_t fwd_step = 0; fwd_step < 6; ++fwd_step) {
            const size_t tail_og = sequence.back();
            std::optional<size_t> best_next_og;
            for (size_t cand_og_idx : transitions[tail_og]) {
                const OrientedGate& cand_og = oriented_gates[cand_og_idx];
                bool already_used = false;
                for (size_t existing_og : sequence) {
                    const OrientedGate& ex = oriented_gates[existing_og];
                    if (ex.gate_idx == cand_og.gate_idx ||
                        ex.left_cone == cand_og.right_cone ||
                        ex.right_cone == cand_og.left_cone ||
                        (ex.left_cone == cand_og.left_cone && ex.right_cone == cand_og.right_cone)) {
                        already_used = true;
                        break;
                    }
                }
                if (already_used) {
                    continue;
                }
                // Ensure the gate is ahead of the vehicle and continues smoothly along the previous step tangent.
                if ((cand_og.midpoint_m - last_t_w).dot(last_heading) < -0.5) {
                    continue;
                }
                if (sequence.size() >= 2) {
                    const Eigen::Vector2d prev_step =
                        (oriented_gates[tail_og].midpoint_m -
                         oriented_gates[sequence[sequence.size() - 2]].midpoint_m).normalized();
                    const Eigen::Vector2d curr_step =
                        (cand_og.midpoint_m - oriented_gates[tail_og].midpoint_m).normalized();
                    if (prev_step.dot(curr_step) < 0.78) {
                        continue;
                    }
                }
                best_next_og = cand_og_idx;
                break;
            }
            if (!best_next_og.has_value()) {
                break;
            }
            sequence.push_back(*best_next_og);
        }
    }

    // When a full lap is completed, trim any trailing gates that have wrapped past the first gate.
    while (slam_lap_completed && sequence.size() > config.min_closed_loop_gates) {
        const OrientedGate& g_start = oriented_gates[sequence.front()];
        const OrientedGate& g_end = oriented_gates[sequence.back()];
        const Eigen::Vector2d diff = g_start.midpoint_m - g_end.midpoint_m;
        const double gap_m = diff.norm();
        if (gap_m <= 16.0 && diff.dot(g_start.forward_normal) < 0.45) {
            sequence.pop_back();
        } else {
            break;
        }
    }

    return sequence;
}

// Checks whether an ordered sequence of OrientedGates forms a verified closed loop.
[[nodiscard]] bool verify_closed_loop_gate_sequence(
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

    const double gap_m = (start_mid - end_mid).norm();
    const double total_arc_m = arc_m + gap_m;
    const double max_allowed_gap_m = (slam_lap_completed && has_trajectory)
        ? std::max(18.0, utils::siValue(config.max_loop_closure_gate_gap))
        : utils::siValue(config.max_loop_closure_gate_gap);
    if (total_arc_m < utils::siValue(config.min_closed_loop_arc_length) ||
        max_exc_m < utils::siValue(config.min_closed_loop_excursion) ||
        gap_m > max_allowed_gap_m) {
        return false;
    }

    const Eigen::Vector2d& n_start = oriented_gates[og_indices.front()].forward_normal;
    const Eigen::Vector2d& n_end = oriented_gates[og_indices.back()].forward_normal;
    const double min_cos = (slam_lap_completed && has_trajectory)
        ? std::cos(utils::siValue(utils::degAngle(68.0)))
        : std::cos(utils::siValue(config.max_loop_closure_heading_diff));
    if (n_start.dot(n_end) < min_cos) {
        return false;
    }

    if (gap_m > 0.25) {
        const Eigen::Vector2d close_dir = (start_mid - end_mid) / gap_m;
        const double min_close_dot = (slam_lap_completed && has_trajectory) ? -0.15 : 0.15;
        if (close_dir.dot(n_end) < min_close_dot || close_dir.dot(n_start) < min_close_dot) {
            return false;
        }
    }

    return true;
}

// Generates and scores candidate centerline paths from plausible cross-track edges using multi-seed beam search.
[[nodiscard]] std::vector<CenterlineCandidate> generate_centerline_candidates(
    const DelaunayMesh& mesh,
    std::span<const CrossTrackEdge> gates,
    std::span<const BoundaryCone> cones,
    std::span<const Eigen::Vector2d> cone_coords_m,
    std::span<const geometry::Pose2d> single_lap_poses,
    std::span<const uint64_t> single_lap_frames,
    bool slam_lap_completed,
    const TrackReconstructorConfig& config
) {
    if (gates.empty()) {
        return {};
    }

    // Build 2 OrientedGates per CrossTrackEdge.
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

    // Precompute Delaunay triangle adjacency between CrossTrackEdges.
    std::vector<std::vector<size_t>> delaunay_neighbors(gates.size());
    for (size_t i = 0; i < gates.size(); ++i) {
        const DelaunayEdge& ei = mesh.edges[gates[i].edge_index];
        for (size_t j = i + 1; j < gates.size(); ++j) {
            const DelaunayEdge& ej = mesh.edges[gates[j].edge_index];
            const bool share_tri =
                (ei.tri_a.has_value() && (ei.tri_a == ej.tri_a || ei.tri_a == ej.tri_b)) ||
                (ei.tri_b.has_value() && (ei.tri_b == ej.tri_a || ei.tri_b == ej.tri_b));
            if (share_tri) {
                delaunay_neighbors[i].push_back(j);
                delaunay_neighbors[j].push_back(i);
            }
        }
    }

    // Precompute valid forward transitions between OrientedGates (keeping top 6 outgoing transitions per gate).
    const size_t n_og = oriented_gates.size();
    std::vector<std::vector<size_t>> transitions(n_og);
    const double min_step_m = utils::siValue(config.min_gate_step_length);
    const double max_step_m = utils::siValue(config.max_gate_step_length);
    const double min_normal_cos = std::cos(utils::siValue(config.max_gate_normal_misalignment));
    const double min_turn_cos = std::cos(utils::siValue(config.max_step_heading_change));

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
            if (ga.gate_idx == oriented_gates[b].gate_idx) {
                continue;
            }
            const OrientedGate& gb = oriented_gates[b];

            // Prevent left/right boundary cross-over if sharing a vertex.
            if (ga.left_cone == gb.right_cone || ga.right_cone == gb.left_cone) {
                continue;
            }

            const Eigen::Vector2d delta = gb.midpoint_m - ga.midpoint_m;
            const double dist_m = delta.norm();
            if (dist_m < min_step_m || dist_m > max_step_m) {
                continue;
            }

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
                (is_del_adj ? 0.35 : 0.0) +
                0.35 * (align_a + align_b) +
                0.30 * (gb.color_score + gb.width_score) -
                0.08 * dist_m;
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
        const size_t keep = std::min<size_t>(5, local_cands.size());
        transitions[a].reserve(keep);
        for (size_t k = 0; k < keep; ++k) {
            transitions[a].push_back(local_cands[k].target_og);
        }
    }

    // Select seed OrientedGates near the start pose (or highest-scoring gates when no trajectory is provided).
    Eigen::Vector2d ref_start_pos(0.0, 0.0);
    Eigen::Vector2d ref_start_dir(1.0, 0.0);
    if (!single_lap_poses.empty()) {
        ref_start_pos = utils::siValue(single_lap_poses.front().translation);
        const double yaw0 = utils::siValue(single_lap_poses.front().yaw);
        ref_start_dir = Eigen::Vector2d(std::cos(yaw0), std::sin(yaw0));
    } else if (!cones.empty()) {
        // Choose the cross-track gate closest to the origin or minimum X with best color+width score.
        double best_seed_val = -1.0e30;
        for (const OrientedGate& og : oriented_gates) {
            const double origin_dist = og.midpoint_m.norm();
            const double forward_bias = (og.forward_normal.x() >= -0.2) ? 0.3 : 0.0;
            const double val =
                og.color_score + og.width_score + forward_bias - 0.08 * origin_dist;
            if (val > best_seed_val) {
                best_seed_val = val;
                ref_start_pos = og.midpoint_m;
                ref_start_dir = og.forward_normal;
            }
        }
    }

    struct SeedRank {
        size_t og_idx{0};
        double rank_score{0.0};
    };
    std::vector<SeedRank> seed_ranks;
    seed_ranks.reserve(n_og);
    for (size_t i = 0; i < n_og; ++i) {
        const OrientedGate& og = oriented_gates[i];
        const double dist_start = (og.midpoint_m - ref_start_pos).norm();
        const double dir_align = og.forward_normal.dot(ref_start_dir);
        if (dist_start <= 12.0 && dir_align >= 0.1) {
            seed_ranks.push_back(SeedRank{
                .og_idx = i,
                .rank_score =
                    0.45 * og.color_score +
                    0.35 * og.width_score +
                    0.30 * dir_align -
                    0.06 * dist_start
            });
        }
    }
    if (seed_ranks.empty()) {
        for (size_t i = 0; i < n_og; ++i) {
            const OrientedGate& og = oriented_gates[i];
            seed_ranks.push_back(SeedRank{
                .og_idx = i,
                .rank_score = 0.5 * og.color_score + 0.5 * og.width_score
            });
        }
    }
    std::ranges::sort(seed_ranks, [](const SeedRank& a, const SeedRank& b) {
        return a.rank_score > b.rank_score;
    });

    double reference_arc_m = std::max(20.0, static_cast<double>(gates.size()) * 1.8);
    if (single_lap_poses.size() >= 2) {
        double traj_arc_m = 0.0;
        for (size_t i = 1; i < single_lap_poses.size(); ++i) {
            const Eigen::Vector2d p0 = utils::siValue(single_lap_poses[i - 1].translation);
            const Eigen::Vector2d p1 = utils::siValue(single_lap_poses[i].translation);
            traj_arc_m += (p1 - p0).norm();
        }
        reference_arc_m = std::max(14.0, traj_arc_m);
    }

    const size_t active_beam_width = (single_lap_poses.size() >= 25)
        ? std::min<size_t>(4, config.beam_width)
        : config.beam_width;
    const size_t num_seeds = std::min<size_t>(active_beam_width, seed_ranks.size());
    struct BeamState {
        std::vector<size_t> path{};
        double score{0.0};
        bool finished{false};
        bool closed_loop{false};
    };

    std::vector<BeamState> beam;
    beam.reserve(active_beam_width * 2);
    for (size_t s = 0; s < num_seeds; ++s) {
        const size_t og_idx = seed_ranks[s].og_idx;
        const OrientedGate& og = oriented_gates[og_idx];
        BeamState st;
        st.path = {og_idx};
        st.score = 0.5 * (og.color_score + og.width_score);
        beam.push_back(std::move(st));
    }

    const size_t max_steps = std::min<size_t>(gates.size(), 60);
    for (size_t step = 0; step < max_steps; ++step) {
        std::vector<BeamState> next_beam;
        next_beam.reserve(beam.size() * 4);
        bool any_expanded = false;

        for (const BeamState& st : beam) {
            if (st.finished) {
                next_beam.push_back(st);
                continue;
            }

            const size_t tail_og = st.path.back();
            const size_t head_og = st.path.front();
            bool expanded_this = false;

            for (size_t next_og : transitions[tail_og]) {
                // Check if transitioning back to head_og closes the loop!
                if (next_og == head_og && st.path.size() >= config.min_closed_loop_gates) {
                    if (verify_closed_loop_gate_sequence(
                            st.path,
                            oriented_gates,
                            slam_lap_completed,
                            !single_lap_poses.empty(),
                            config
                        )) {
                        BeamState closed_st = st;
                        closed_st.finished = true;
                        closed_st.closed_loop = true;
                        closed_st.score = score_oriented_gate_sequence(
                            closed_st.path,
                            oriented_gates,
                            cone_coords_m,
                            true,
                            reference_arc_m,
                            config
                        ).total_score;
                        next_beam.push_back(std::move(closed_st));
                        expanded_this = true;
                        any_expanded = true;
                    }
                    continue;
                }

                const OrientedGate& cand_og = oriented_gates[next_og];
                bool edge_used = false;
                bool left_used = false;
                bool right_used = false;
                for (size_t prev_og_idx : st.path) {
                    const OrientedGate& prev_og = oriented_gates[prev_og_idx];
                    if (prev_og.gate_idx == cand_og.gate_idx) {
                        edge_used = true;
                        break;
                    }
                    if (prev_og.left_cone == cand_og.left_cone) {
                        left_used = true;
                    }
                    if (prev_og.right_cone == cand_og.right_cone) {
                        right_used = true;
                    }
                }
                if (edge_used || (left_used && right_used)) {
                    continue;
                }

                // Prevent turning sharply backward relative to the previous step.
                if (st.path.size() >= 2) {
                    const Eigen::Vector2d prev_step =
                        (oriented_gates[tail_og].midpoint_m -
                         oriented_gates[st.path[st.path.size() - 2]].midpoint_m).normalized();
                    const Eigen::Vector2d curr_step =
                        (cand_og.midpoint_m - oriented_gates[tail_og].midpoint_m).normalized();
                    if (prev_step.dot(curr_step) < min_turn_cos) {
                        continue;
                    }
                }

                BeamState child = st;
                child.path.push_back(next_og);
                child.score = score_oriented_gate_sequence(
                    child.path,
                    oriented_gates,
                    cone_coords_m,
                    false,
                    reference_arc_m,
                    config
                ).total_score;
                next_beam.push_back(std::move(child));
                expanded_this = true;
                any_expanded = true;
            }

            if (!expanded_this) {
                BeamState finished_st = st;
                finished_st.finished = true;
                finished_st.closed_loop = verify_closed_loop_gate_sequence(
                    finished_st.path,
                    oriented_gates,
                    slam_lap_completed,
                    !single_lap_poses.empty(),
                    config
                );
                finished_st.score = score_oriented_gate_sequence(
                    finished_st.path,
                    oriented_gates,
                    cone_coords_m,
                    finished_st.closed_loop,
                    reference_arc_m,
                    config
                ).total_score;
                next_beam.push_back(std::move(finished_st));
            }
        }

        std::ranges::sort(next_beam, [](const BeamState& a, const BeamState& b) {
            return a.score > b.score;
        });
        if (next_beam.size() > active_beam_width) {
            next_beam.resize(active_beam_width);
        }
        beam = std::move(next_beam);
        if (!any_expanded) {
            break;
        }
    }

    std::vector<CenterlineCandidate> candidates;
    candidates.reserve(beam.size() + 1);

    // If a vehicle trajectory is available, also evaluate the trajectory-guided gate sequence.
    double traj_cand_arc_m = 0.0;
    if (!single_lap_poses.empty()) {
        const std::vector<size_t> traj_seq = build_trajectory_guided_gate_sequence(
            oriented_gates,
            gates,
            cones,
            transitions,
            single_lap_poses,
            single_lap_frames,
            slam_lap_completed,
            config
        );
        if (traj_seq.size() >= 2) {
            const bool is_closed = verify_closed_loop_gate_sequence(
                traj_seq,
                oriented_gates,
                slam_lap_completed,
                true,
                config
            );
            CenterlineCandidate traj_cand = build_candidate_from_oriented_gates(
                traj_seq,
                oriented_gates,
                gates,
                cone_coords_m,
                is_closed,
                reference_arc_m,
                config
            );
            traj_cand_arc_m = utils::siValue(traj_cand.arc_length);
            // Corridor-agreement bonus when trajectory guides the sequence across turns/gaps.
            traj_cand.score.geometry_score = std::min(1.0, traj_cand.score.geometry_score + 0.08);
            traj_cand.score.total_score += 0.12;
            candidates.push_back(std::move(traj_cand));
        }
    }

    for (const BeamState& st : beam) {
        const bool is_closed = st.closed_loop || verify_closed_loop_gate_sequence(
            st.path,
            oriented_gates,
            slam_lap_completed,
            !single_lap_poses.empty(),
            config
        );
        CenterlineCandidate beam_cand = build_candidate_from_oriented_gates(
            st.path,
            oriented_gates,
            gates,
            cone_coords_m,
            is_closed,
            reference_arc_m,
            config
        );
        if (traj_cand_arc_m > 1.0) {
            const double rel_coverage = std::clamp(
                utils::siValue(beam_cand.arc_length) / traj_cand_arc_m,
                0.15,
                1.0
            );
            beam_cand.score.total_score *= rel_coverage;
        }
        candidates.push_back(std::move(beam_cand));
    }

    std::ranges::sort(
        candidates,
        [](const CenterlineCandidate& a, const CenterlineCandidate& b) {
            return a.score.total_score > b.score.total_score;
        }
    );
    if (candidates.size() > config.max_candidate_paths) {
        candidates.resize(config.max_candidate_paths);
    }

    return candidates;
}

// Bridges missing-cone gaps and single-rail sections (both interior gaps and forward single-rail lookahead)
// by inserting virtual centerline waypoints offset by $\frac{1}{2}\hat{w}$ along the inward rail normal.
[[nodiscard]] size_t insert_virtual_bridges_for_unmatched_cones(
    std::vector<CenterlineWaypoint>& waypoints,
    std::span<const BoundaryCone> cones,
    std::span<const geometry::Pose2d> single_lap_poses,
    utils::Length nominal_width,
    bool is_closed_loop
) {
    if (waypoints.size() < 2) {
        return 0;
    }

    std::unordered_set<utils::LandmarkId> matched_ids;
    matched_ids.reserve(cones.size());
    for (const CenterlineWaypoint& wp : waypoints) {
        if (wp.left_landmark_id.has_value()) {
            matched_ids.insert(*wp.left_landmark_id);
        }
        if (wp.right_landmark_id.has_value()) {
            matched_ids.insert(*wp.right_landmark_id);
        }
    }

    const double half_w_m = 0.5 * utils::siValue(nominal_width);
    size_t bridged_count = 0;

    // 1. Interior single-rail gaps: group unmatched cones by their closest segment $[k, k + 1]$,
    // sort them by longitudinal parameter $t \in [0.12, 0.88]$, and insert from back to front.
    const size_t n_wp = waypoints.size();
    const size_t n_segs = is_closed_loop ? n_wp : (n_wp - 1);
    std::vector<uint64_t> wp_frames(n_wp, 0);
    uint64_t max_wp_frame = 0;
    for (size_t k = 0; k < n_wp; ++k) {
        for (const BoundaryCone& bc : cones) {
            if (waypoints[k].left_landmark_id == bc.landmark_id ||
                waypoints[k].right_landmark_id == bc.landmark_id) {
                wp_frames[k] = (wp_frames[k] > 0 && bc.created_frame > 0)
                    ? std::min(wp_frames[k], bc.created_frame)
                    : std::max(wp_frames[k], bc.created_frame);
            }
        }
        max_wp_frame = std::max(max_wp_frame, wp_frames[k]);
    }

    struct SegmentInsertion {
        double proj_t{0.0};
        CenterlineWaypoint waypoint{};
    };
    std::vector<std::vector<SegmentInsertion>> per_seg_insertions(n_segs);

    for (const BoundaryCone& cone : cones) {
        if (matched_ids.contains(cone.landmark_id) ||
            cone.assigned_side == BoundarySide::Unknown) {
            continue;
        }

        const Eigen::Vector2d p_c = utils::siValue(cone.position);

        double best_dist_m = 1.0e30;
        size_t best_seg = n_segs;
        double best_proj_t = 0.5;
        Eigen::Vector2d best_tangent = Eigen::Vector2d::UnitX();

        for (size_t k = 0; k < n_segs; ++k) {
            if (cone.created_frame > 0 && cone.created_frame <= max_wp_frame) {
                const uint64_t seg_f = (wp_frames[k] > 0) ? wp_frames[k] : wp_frames[(k + 1) % n_wp];
                if (seg_f > 0) {
                    const uint64_t d_create = (seg_f > cone.created_frame)
                        ? (seg_f - cone.created_frame)
                        : (cone.created_frame - seg_f);
                    const bool closing_seam = is_closed_loop && (k + 1 == n_segs) &&
                        (cone.created_frame <= 120 || cone.created_frame + 120 >= max_wp_frame);
                    if (d_create > 140 && !closing_seam) {
                        continue;
                    }
                }
            }
            const Eigen::Vector2d a = utils::siValue(waypoints[k].position);
            const Eigen::Vector2d b = utils::siValue(waypoints[(k + 1) % n_wp].position);
            const Eigen::Vector2d ab = b - a;
            const double len = ab.norm();
            if (len <= 1.0e-4) {
                continue;
            }
            const double t = (p_c - a).dot(ab) / (len * len);
            const double clamped_t = std::clamp(t, -0.25, 1.25);
            const Eigen::Vector2d closest = a + clamped_t * ab;
            const double dist = (p_c - closest).norm();
            if (dist < best_dist_m) {
                best_dist_m = dist;
                best_seg = k;
                best_proj_t = t;
                best_tangent = ab / len;
            }
        }

        if (best_seg >= n_segs || best_dist_m > 5.2 || best_dist_m < 0.5) {
            continue;
        }

        const Eigen::Vector2d a = utils::siValue(waypoints[best_seg].position);
        const Eigen::Vector2d b = utils::siValue(waypoints[(best_seg + 1) % n_wp].position);
        const double seg_len_m = (b - a).norm();
        if (best_proj_t >= 0.12 && best_proj_t <= 0.88 && seg_len_m >= 2.2) {
            const Eigen::Vector2d left_normal(-best_tangent.y(), best_tangent.x());
            const double signed_lat_m = (p_c - a).dot(left_normal);
            const bool is_left = (signed_lat_m >= 0.0);
            const BoundarySide geom_side = is_left ? BoundarySide::Left : BoundarySide::Right;
            if (cone.assigned_side != geom_side) {
                continue;
            }
            const Eigen::Vector2d inward_offset = is_left
                ? (-half_w_m * left_normal)
                : ( half_w_m * left_normal);
            const Eigen::Vector2d virt_mid =
                0.65 * (p_c + inward_offset) +
                0.35 * (a + std::clamp(best_proj_t, 0.15, 0.85) * (b - a));

            CenterlineWaypoint virt_wp{
                .position = utils::pos2d(virt_mid),
                .track_width = nominal_width,
                .left_landmark_id = is_left ? std::optional(cone.landmark_id) : std::nullopt,
                .right_landmark_id = is_left ? std::nullopt : std::optional(cone.landmark_id),
                .left_cone_position = is_left ? std::optional(cone.position) : std::nullopt,
                .right_cone_position = is_left ? std::nullopt : std::optional(cone.position),
                .is_virtual_bridge = true
            };
            per_seg_insertions[best_seg].push_back(SegmentInsertion{
                .proj_t = best_proj_t,
                .waypoint = std::move(virt_wp)
            });
            matched_ids.insert(cone.landmark_id);
            ++bridged_count;
        }
    }

    for (size_t seg_rev = n_segs; seg_rev > 0; --seg_rev) {
        const size_t k = seg_rev - 1;
        auto& ins = per_seg_insertions[k];
        if (ins.empty()) {
            continue;
        }
        std::ranges::sort(ins, [](const SegmentInsertion& lhs, const SegmentInsertion& rhs) {
            return lhs.proj_t < rhs.proj_t;
        });

        const Eigen::Vector2d a = utils::siValue(waypoints[k].position);
        const Eigen::Vector2d b = utils::siValue(waypoints[(k + 1) % n_wp].position);
        const double seg_len_m = (b - a).norm();

        std::vector<SegmentInsertion> merged;
        merged.reserve(ins.size());
        for (const SegmentInsertion& item : ins) {
            if (!merged.empty() &&
                (item.proj_t - merged.back().proj_t) * seg_len_m < 1.8) {
                CenterlineWaypoint& prev_wp = merged.back().waypoint;
                const Eigen::Vector2d avg_pos = 0.5 * (
                    utils::siValue(prev_wp.position) +
                    utils::siValue(item.waypoint.position)
                );
                prev_wp.position = utils::pos2d(avg_pos);
                if (!prev_wp.left_landmark_id.has_value()) {
                    prev_wp.left_landmark_id = item.waypoint.left_landmark_id;
                    prev_wp.left_cone_position = item.waypoint.left_cone_position;
                }
                if (!prev_wp.right_landmark_id.has_value()) {
                    prev_wp.right_landmark_id = item.waypoint.right_landmark_id;
                    prev_wp.right_cone_position = item.waypoint.right_cone_position;
                }
                continue;
            }
            merged.push_back(item);
        }

        for (size_t idx = merged.size(); idx > 0; --idx) {
            waypoints.insert(
                waypoints.begin() + static_cast<std::ptrdiff_t>(k + 1),
                merged[idx - 1].waypoint
            );
        }
    }

    // 2. Forward extension ahead of waypoints.back() on partial tracks:
    // pair matched Left+Right cone gates when both rails are visible, or offset inward by $\frac{1}{2}\hat{w}$
    // from a single visible rail while requiring smooth tangent continuity ($\le 35^\circ$).
    if (!is_closed_loop && waypoints.size() >= 2) {
        Eigen::Vector2d curr_end = utils::siValue(waypoints.back().position);
        Eigen::Vector2d prev_end = utils::siValue(waypoints[waypoints.size() - 2].position);
        Eigen::Vector2d curr_tan = (curr_end - prev_end).norm() > 1.0e-4
            ? (curr_end - prev_end).normalized()
            : Eigen::Vector2d::UnitX();

        if (!single_lap_poses.empty()) {
            const Eigen::Vector2d veh_t = utils::siValue(single_lap_poses.back().translation);
            const double veh_yaw = utils::siValue(single_lap_poses.back().yaw);
            const Eigen::Vector2d veh_dir(std::cos(veh_yaw), std::sin(veh_yaw));
            if ((veh_t - curr_end).norm() <= 12.0 && curr_tan.dot(veh_dir) >= 0.25) {
                curr_tan = (0.5 * curr_tan + 0.5 * veh_dir).normalized();
            }
        }

        std::optional<Eigen::Vector2d> last_left_pos;
        std::optional<Eigen::Vector2d> last_right_pos;
        for (const CenterlineWaypoint& wp : waypoints) {
            if (wp.left_cone_position.has_value()) {
                last_left_pos = utils::siValue(*wp.left_cone_position);
            }
            if (wp.right_cone_position.has_value()) {
                last_right_pos = utils::siValue(*wp.right_cone_position);
            }
        }

        for (size_t step = 0; step < 6; ++step) {
            const BoundaryCone* best_left_cone = nullptr;
            Eigen::Vector2d best_left_virt = Eigen::Vector2d::Zero();
            Eigen::Vector2d best_left_tan = curr_tan;
            double best_left_score = 1.0e30;
            double best_left_fwd = 0.0;

            const BoundaryCone* best_right_cone = nullptr;
            Eigen::Vector2d best_right_virt = Eigen::Vector2d::Zero();
            Eigen::Vector2d best_right_tan = curr_tan;
            double best_right_score = 1.0e30;
            double best_right_fwd = 0.0;

            for (const BoundaryCone& cone : cones) {
                if (matched_ids.contains(cone.landmark_id) ||
                    cone.assigned_side == BoundarySide::Unknown ||
                    cone.color_reclassified) {
                    continue;
                }
                const Eigen::Vector2d p_c = utils::siValue(cone.position);
                const Eigen::Vector2d rel_end = p_c - curr_end;
                const double fwd_m = rel_end.dot(curr_tan);
                const double dist_end_m = rel_end.norm();
                if (fwd_m < 0.50 || fwd_m > 8.5 || dist_end_m > 9.0) {
                    continue;
                }

                const Eigen::Vector2d curr_left_normal(-curr_tan.y(), curr_tan.x());
                const double signed_lat_m = rel_end.dot(curr_left_normal);
                const bool is_left = (cone.assigned_side == BoundarySide::Left);
                if (is_left && (signed_lat_m < 0.25 || signed_lat_m > 5.0)) {
                    continue;
                }
                if (!is_left && (signed_lat_m > -0.25 || signed_lat_m < -5.0)) {
                    continue;
                }

                Eigen::Vector2d rail_tan = curr_tan;
                double rail_step_m = dist_end_m;

                if (is_left && last_left_pos.has_value()) {
                    const Eigen::Vector2d d_rail = p_c - *last_left_pos;
                    rail_step_m = d_rail.norm();
                    if (rail_step_m < 0.85 || rail_step_m > 8.0) {
                        continue;
                    }
                    rail_tan = d_rail / rail_step_m;
                    if (rail_tan.dot(curr_tan) < 0.78) {
                        continue;
                    }
                } else if (!is_left && last_right_pos.has_value()) {
                    const Eigen::Vector2d d_rail = p_c - *last_right_pos;
                    rail_step_m = d_rail.norm();
                    if (rail_step_m < 0.85 || rail_step_m > 8.0) {
                        continue;
                    }
                    rail_tan = d_rail / rail_step_m;
                    if (rail_tan.dot(curr_tan) < 0.78) {
                        continue;
                    }
                }

                const Eigen::Vector2d left_normal(-rail_tan.y(), rail_tan.x());
                const Eigen::Vector2d inward_offset = is_left
                    ? (-half_w_m * left_normal)
                    : ( half_w_m * left_normal);
                const Eigen::Vector2d virt_pos = p_c + inward_offset;
                const Eigen::Vector2d step_vec = virt_pos - curr_end;
                const double step_len = step_vec.norm();
                if (step_len < 0.80 || step_len > 8.0 ||
                    (step_vec / step_len).dot(curr_tan) < 0.82) {
                    continue;
                }

                if (is_left && rail_step_m < best_left_score) {
                    best_left_score = rail_step_m;
                    best_left_cone = &cone;
                    best_left_virt = virt_pos;
                    best_left_tan = rail_tan;
                    best_left_fwd = fwd_m;
                } else if (!is_left && rail_step_m < best_right_score) {
                    best_right_score = rail_step_m;
                    best_right_cone = &cone;
                    best_right_virt = virt_pos;
                    best_right_tan = rail_tan;
                    best_right_fwd = fwd_m;
                }
            }

            if (best_left_cone == nullptr && best_right_cone == nullptr) {
                break;
            }

            // If both Left and Right cones exist at comparable forward station, pair them as a gate midpoint!
            if (best_left_cone != nullptr && best_right_cone != nullptr &&
                std::abs(best_left_fwd - best_right_fwd) <= 2.8) {
                const Eigen::Vector2d p_l = utils::siValue(best_left_cone->position);
                const Eigen::Vector2d p_r = utils::siValue(best_right_cone->position);
                const double gate_w = (p_l - p_r).norm();
                if (gate_w >= 1.8 && gate_w <= 6.8) {
                    const Eigen::Vector2d mid_pos = 0.5 * (p_l + p_r);
                    const Eigen::Vector2d step_vec = mid_pos - curr_end;
                    const double step_len = step_vec.norm();
                    if (step_len >= 0.80 && (step_vec / step_len).dot(curr_tan) >= 0.78) {
                        waypoints.push_back(CenterlineWaypoint{
                            .position = utils::pos2d(mid_pos),
                            .track_width = utils::length(gate_w),
                            .left_landmark_id = best_left_cone->landmark_id,
                            .right_landmark_id = best_right_cone->landmark_id,
                            .left_cone_position = best_left_cone->position,
                            .right_cone_position = best_right_cone->position,
                            .is_virtual_bridge = false
                        });
                        matched_ids.insert(best_left_cone->landmark_id);
                        matched_ids.insert(best_right_cone->landmark_id);
                        ++bridged_count;
                        curr_tan = (0.4 * curr_tan + 0.6 * (step_vec / step_len)).normalized();
                        curr_end = mid_pos;
                        last_left_pos = p_l;
                        last_right_pos = p_r;
                        continue;
                    }
                }
            }

            const bool use_left = (best_left_cone != nullptr) &&
                (best_right_cone == nullptr || best_left_score <= best_right_score);
            const BoundaryCone* chosen = use_left ? best_left_cone : best_right_cone;
            const Eigen::Vector2d chosen_virt = use_left ? best_left_virt : best_right_virt;
            const Eigen::Vector2d chosen_tan = use_left ? best_left_tan : best_right_tan;

            waypoints.push_back(CenterlineWaypoint{
                .position = utils::pos2d(chosen_virt),
                .track_width = nominal_width,
                .left_landmark_id = use_left ? std::optional(chosen->landmark_id) : std::nullopt,
                .right_landmark_id = use_left ? std::nullopt : std::optional(chosen->landmark_id),
                .left_cone_position = use_left ? std::optional(chosen->position) : std::nullopt,
                .right_cone_position = use_left ? std::nullopt : std::optional(chosen->position),
                .is_virtual_bridge = true
            });
            matched_ids.insert(chosen->landmark_id);
            ++bridged_count;

            curr_tan = (0.5 * curr_tan + 0.5 * chosen_tan).normalized();
            curr_end = chosen_virt;
            if (use_left) {
                last_left_pos = utils::siValue(chosen->position);
            } else {
                last_right_pos = utils::siValue(chosen->position);
            }
        }
    }

    return bridged_count;
}

// Relaxes staggered gate midpoints with gate-bounded Laplacian smoothing and filters closely spaced knots.
[[nodiscard]] std::vector<CenterlineWaypoint> smooth_and_downsample_waypoints(
    std::vector<CenterlineWaypoint> waypoints,
    bool is_closed_loop,
    const TrackReconstructorConfig& config
) {
    if (waypoints.size() < 2) {
        return waypoints;
    }

    // 1. Downsample consecutive waypoints closer than min_knot_spacing.
    const double min_spacing_m = std::max(0.25, utils::siValue(config.min_knot_spacing));
    std::vector<CenterlineWaypoint> filtered;
    filtered.reserve(waypoints.size());
    for (const CenterlineWaypoint& wp : waypoints) {
        if (filtered.empty()) {
            filtered.push_back(wp);
            continue;
        }
        const double d_m = utils::siValue(utils::distance(wp.position, filtered.back().position));
        if (d_m < min_spacing_m) {
            // Merge into the previous waypoint while keeping newly discovered landmark IDs.
            const Eigen::Vector2d avg_m =
                0.5 * (utils::siValue(filtered.back().position) + utils::siValue(wp.position));
            filtered.back().position = utils::pos2d(avg_m);
            if (!filtered.back().left_landmark_id.has_value()) {
                filtered.back().left_landmark_id = wp.left_landmark_id;
                filtered.back().left_cone_position = wp.left_cone_position;
            }
            if (!filtered.back().right_landmark_id.has_value()) {
                filtered.back().right_landmark_id = wp.right_landmark_id;
                filtered.back().right_cone_position = wp.right_cone_position;
            }
            continue;
        }
        filtered.push_back(wp);
    }

    while (is_closed_loop && filtered.size() >= 4) {
        const double wrap_d_m = utils::siValue(
            utils::distance(filtered.back().position, filtered.front().position)
        );
        if (wrap_d_m < min_spacing_m) {
            filtered.pop_back();
        } else {
            break;
        }
    }

    // 2. Corridor-bounded Laplacian smoothing to remove staggered-cone and diagonal-gate zig-zag.
    const size_t n = filtered.size();
    if (n >= 3) {
        const double alpha = std::clamp(config.midpoint_smoothing_alpha, 0.0, 0.65);
        std::vector<Eigen::Vector2d> orig_pts(n);
        for (size_t i = 0; i < n; ++i) {
            orig_pts[i] = utils::siValue(filtered[i].position);
        }

        std::vector<Eigen::Vector2d> curr_pts = orig_pts;
        std::vector<Eigen::Vector2d> next_pts = curr_pts;
        for (uint32_t pass = 0; pass < config.midpoint_smoothing_passes; ++pass) {
            for (size_t i = 0; i < n; ++i) {
                if (!is_closed_loop && (i == 0 || i + 1 == n)) {
                    next_pts[i] = curr_pts[i];
                    continue;
                }
                const size_t prev_i = (i + n - 1) % n;
                const size_t next_i = (i + 1) % n;
                Eigen::Vector2d candidate =
                    (1.0 - alpha) * curr_pts[i] + 0.5 * alpha * (curr_pts[prev_i] + curr_pts[next_i]);

                // Keep the smoothed knot within the safe corridor disk around its original gate midpoint.
                const double max_offset_m =
                    0.38 * std::max(2.0, utils::siValue(filtered[i].track_width));
                const Eigen::Vector2d delta = candidate - orig_pts[i];
                const double delta_norm = delta.norm();
                if (delta_norm > max_offset_m) {
                    candidate = orig_pts[i] + (max_offset_m / delta_norm) * delta;
                }
                next_pts[i] = candidate;
            }
            curr_pts = next_pts;
        }

        for (size_t i = 0; i < n; ++i) {
            filtered[i].position = utils::pos2d(curr_pts[i]);
        }
    }

    // 3. Post-smoothing spacing pass in case relaxation moved adjacent knots closer than min_knot_spacing.
    std::vector<CenterlineWaypoint> post_filtered;
    post_filtered.reserve(filtered.size());
    for (const CenterlineWaypoint& wp : filtered) {
        if (post_filtered.empty()) {
            post_filtered.push_back(wp);
            continue;
        }
        const double d_m =
            utils::siValue(utils::distance(wp.position, post_filtered.back().position));
        if (d_m < min_spacing_m) {
            continue;
        }
        post_filtered.push_back(wp);
    }
    while (is_closed_loop && post_filtered.size() >= 4) {
        const double wrap_d_m = utils::siValue(
            utils::distance(post_filtered.back().position, post_filtered.front().position)
        );
        if (wrap_d_m < min_spacing_m) {
            post_filtered.pop_back();
        } else {
            break;
        }
    }

    return post_filtered;
}

} // namespace

const char* boundary_side_to_label(BoundarySide side) noexcept {
    switch (side) {
        case BoundarySide::Left:
            return "LEFT";
        case BoundarySide::Right:
            return "RIGHT";
        case BoundarySide::Unknown:
            return "UNKNOWN";
    }
    return "UNKNOWN";
}

const char* track_reconstruction_status_to_label(
    TrackReconstructionStatus status
) noexcept {
    switch (status) {
        case TrackReconstructionStatus::InsufficientCones:
            return "INSUFFICIENT_CONES";
        case TrackReconstructionStatus::PartialTrack:
            return "PARTIAL_SPLINE";
        case TrackReconstructionStatus::ClosedLoopTrack:
            return "CLOSED_PERIODIC_SPLINE";
    }
    return "INSUFFICIENT_CONES";
}

std::vector<BoundaryCone> separate_boundary_cones(
    std::span<const mapping::GlobalLandmark> landmarks,
    std::span<const odometry::TrajectoryNode> trajectory,
    const TrackReconstructorConfig& config
) {
    // Filter to Confirmed landmarks first; fall back to active landmarks if fewer than 4 Confirmed exist.
    std::vector<const mapping::GlobalLandmark*> selected_lms;
    selected_lms.reserve(landmarks.size());
    for (const mapping::GlobalLandmark& lm : landmarks) {
        if (lm.status == mapping::LandmarkStatus::Confirmed) {
            selected_lms.push_back(&lm);
        }
    }
    if (selected_lms.size() < 4) {
        selected_lms.clear();
        for (const mapping::GlobalLandmark& lm : landmarks) {
            if (lm.is_active()) {
                selected_lms.push_back(&lm);
            }
        }
    }

    const size_t n = selected_lms.size();
    std::vector<Eigen::Vector2d> coords_m(n);
    std::vector<double> raw_color_left_probs(n, 0.5);
    std::vector<std::optional<double>> pos_left_probs(n);

    for (size_t i = 0; i < n; ++i) {
        const mapping::GlobalLandmark& lm = *selected_lms[i];
        coords_m[i] = utils::siValue(lm.position);
        raw_color_left_probs[i] = compute_color_left_probability(lm, config);
        pos_left_probs[i] = compute_position_left_probability(lm, trajectory, config);
    }

    std::vector<BoundaryCone> out;
    out.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        const mapping::GlobalLandmark& lm = *selected_lms[i];
        const double p_col = raw_color_left_probs[i];
        const std::optional<double> p_pos = pos_left_probs[i];
        const std::optional<double> p_neigh = compute_neighborhood_left_probability(
            i,
            coords_m,
            raw_color_left_probs,
            pos_left_probs
        );

        double log_odds = config.color_logit_weight * logit(p_col);
        if (p_pos.has_value()) {
            log_odds += config.position_logit_weight * logit(*p_pos);
        }
        if (p_neigh.has_value()) {
            // If neighborhood geometry strongly contradicts raw color, let geometric rail evidence dominate.
            const bool strong_neigh_conflict =
                (p_col > 0.7 && *p_neigh < 0.25) ||
                (p_col < 0.3 && *p_neigh > 0.75);
            if (strong_neigh_conflict) {
                log_odds = 0.25 * logit(p_col) +
                           1.85 * config.neighborhood_logit_weight * logit(*p_neigh) +
                           (p_pos.has_value() ? config.position_logit_weight * logit(*p_pos) : 0.0);
            } else {
                log_odds += config.neighborhood_logit_weight * logit(*p_neigh);
            }
        }

        const double p_left = sigmoid(log_odds);
        const double p_right = 1.0 - p_left;

        BoundarySide side = BoundarySide::Unknown;
        if (p_left >= config.confident_side_probability_threshold) {
            side = BoundarySide::Left;
        } else if (p_right >= config.confident_side_probability_threshold) {
            side = BoundarySide::Right;
        }

        out.push_back(BoundaryCone{
            .landmark_id = lm.id,
            .position = lm.position,
            .raw_color = lm.color,
            .assigned_side = side,
            .left_probability = p_left,
            .right_probability = p_right,
            .color_reclassified = does_raw_color_conflict_with_side(lm.color, side),
            .created_frame = lm.created_frame,
            .last_observed_frame = lm.last_observed_frame
        });
    }

    return out;
}

TrackReconstructor::TrackReconstructor(const TrackReconstructorConfig& config)
    : config_(config) {}

void TrackReconstructor::reset() noexcept {
    this->latest_result_ = TrackReconstructionResult{};
}

TrackReconstructionResult TrackReconstructor::reconstruct(
    std::span<const mapping::GlobalLandmark> landmarks,
    std::span<const odometry::TrajectoryNode> trajectory,
    const loop_closure::LoopClosureResult& loop_closure
) {
    const auto t0 = std::chrono::steady_clock::now();

    TrackReconstructionResult res;
    res.diagnostics.input_landmarks_count = landmarks.size();

    // 1. Separate probable left and right boundary cones using positions and color probabilities.
    res.boundary_cones = separate_boundary_cones(landmarks, trajectory, this->config_);
    if (res.boundary_cones.size() < 2) {
        const auto t1 = std::chrono::steady_clock::now();
        res.diagnostics.compute_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        this->latest_result_ = res;
        return res;
    }

    // 2. Build 2D Delaunay triangulation of active mapped cones.
    std::vector<utils::Position2d> cone_positions;
    std::vector<Eigen::Vector2d> cone_coords_m;
    cone_positions.reserve(res.boundary_cones.size());
    cone_coords_m.reserve(res.boundary_cones.size());
    for (const BoundaryCone& bc : res.boundary_cones) {
        cone_positions.push_back(bc.position);
        cone_coords_m.push_back(utils::siValue(bc.position));
    }

    res.delaunay_mesh = compute_delaunay_triangulation(cone_positions);
    res.diagnostics.delaunay_triangles_count = res.delaunay_mesh.triangles.size();
    res.diagnostics.delaunay_edges_count = res.delaunay_mesh.edges.size();

    // 3. Estimate nominal track width and extract plausible cross-track edges.
    const utils::Length nominal_width = estimate_nominal_track_width(
        res.delaunay_mesh,
        res.boundary_cones,
        this->config_
    );
    res.diagnostics.estimated_nominal_width = nominal_width;

    res.cross_track_edges = extract_plausible_cross_track_edges(
        res.delaunay_mesh,
        res.boundary_cones,
        nominal_width,
        loop_closure.diagnostics.lap_completed,
        this->config_
    );
    res.diagnostics.plausible_cross_track_edges_count = res.cross_track_edges.size();

    // 4. Generate and score candidate centerline paths.
    const SingleLapTrajectory single_lap =
        extract_single_lap_trajectory_poses(trajectory, loop_closure, this->config_);

    res.candidates = generate_centerline_candidates(
        res.delaunay_mesh,
        res.cross_track_edges,
        res.boundary_cones,
        cone_coords_m,
        single_lap.poses,
        single_lap.frames,
        loop_closure.diagnostics.lap_completed,
        this->config_
    );
    res.diagnostics.candidate_paths_count = res.candidates.size();

    if (res.candidates.empty() || res.candidates.front().waypoints.size() < 2) {
        const auto t1 = std::chrono::steady_clock::now();
        res.diagnostics.compute_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        this->latest_result_ = res;
        return res;
    }

    // 5. Select the best candidate centerline path, bridge missing-cone gaps, and order boundaries.
    const CenterlineCandidate& best_cand = res.candidates.front();
    res.is_closed_loop = best_cand.is_closed_loop;
    res.diagnostics.best_candidate_score = best_cand.score.total_score;

    std::vector<CenterlineWaypoint> raw_waypoints = best_cand.waypoints;
    res.diagnostics.bridged_missing_cone_gaps = insert_virtual_bridges_for_unmatched_cones(
        raw_waypoints,
        res.boundary_cones,
        single_lap.poses,
        nominal_width,
        res.is_closed_loop
    );

    // Update cone boundary side classifications from the ordered cross-track gates and centerline geometry.
    auto find_boundary_cone = [&](utils::LandmarkId id) -> BoundaryCone* {
        for (BoundaryCone& bc : res.boundary_cones) {
            if (bc.landmark_id == id) {
                return &bc;
            }
        }
        return nullptr;
    };

    for (const CenterlineWaypoint& wp : raw_waypoints) {
        if (wp.left_landmark_id.has_value()) {
            if (BoundaryCone* bc = find_boundary_cone(*wp.left_landmark_id); bc != nullptr) {
                bc->assigned_side = BoundarySide::Left;
                bc->left_probability = std::max(bc->left_probability, 0.78);
                bc->right_probability = 1.0 - bc->left_probability;
                bc->color_reclassified =
                    does_raw_color_conflict_with_side(bc->raw_color, BoundarySide::Left);
            }
        }
        if (wp.right_landmark_id.has_value()) {
            if (BoundaryCone* bc = find_boundary_cone(*wp.right_landmark_id); bc != nullptr) {
                bc->assigned_side = BoundarySide::Right;
                bc->right_probability = std::max(bc->right_probability, 0.78);
                bc->left_probability = 1.0 - bc->right_probability;
                bc->color_reclassified =
                    does_raw_color_conflict_with_side(bc->raw_color, BoundarySide::Right);
            }
        }
    }

    // Project all boundary cones onto the reconstructed centerline corridor so every mapped cone
    // along the left and right rails is included in monotonic arc-length order.
    const size_t n_raw = raw_waypoints.size();
    const size_t n_raw_segs = res.is_closed_loop ? n_raw : (n_raw - 1);
    std::vector<double> raw_cum_s(n_raw + 1, 0.0);
    std::vector<uint64_t> raw_wp_frame(n_raw, 0);
    uint64_t max_raw_wp_frame = 0;
    for (size_t k = 0; k < n_raw; ++k) {
        uint64_t f_est = 0;
        if (raw_waypoints[k].left_landmark_id.has_value()) {
            if (const BoundaryCone* bc = find_boundary_cone(*raw_waypoints[k].left_landmark_id)) {
                f_est = bc->created_frame;
            }
        }
        if (raw_waypoints[k].right_landmark_id.has_value()) {
            if (const BoundaryCone* bc = find_boundary_cone(*raw_waypoints[k].right_landmark_id)) {
                f_est = (f_est > 0 && bc->created_frame > 0)
                    ? std::min(f_est, bc->created_frame)
                    : std::max(f_est, bc->created_frame);
            }
        }
        raw_wp_frame[k] = f_est;
        max_raw_wp_frame = std::max(max_raw_wp_frame, f_est);
    }
    for (size_t k = 0; k < n_raw_segs; ++k) {
        const Eigen::Vector2d a = utils::siValue(raw_waypoints[k].position);
        const Eigen::Vector2d b = utils::siValue(raw_waypoints[(k + 1) % n_raw].position);
        raw_cum_s[k + 1] = raw_cum_s[k] + (b - a).norm();
    }

    struct OrderedBoundaryCone {
        double station_s{0.0};
        BoundaryCone cone{};
    };
    std::vector<OrderedBoundaryCone> ordered_left;
    std::vector<OrderedBoundaryCone> ordered_right;
    ordered_left.reserve(res.boundary_cones.size());
    ordered_right.reserve(res.boundary_cones.size());

    const double max_corridor_half_w = std::max(3.8, 0.95 * utils::siValue(nominal_width));

    for (BoundaryCone& bc : res.boundary_cones) {
        const Eigen::Vector2d p_c = utils::siValue(bc.position);
        double best_dist_m = 1.0e30;
        double best_station_s = 0.0;
        double best_signed_lat = 0.0;
        bool valid_proj = false;

        for (size_t k = 0; k < n_raw_segs; ++k) {
            if (bc.created_frame > 0 && bc.created_frame <= max_raw_wp_frame) {
                const uint64_t seg_f = (raw_wp_frame[k] > 0)
                    ? raw_wp_frame[k]
                    : raw_wp_frame[(k + 1) % n_raw];
                if (seg_f > 0) {
                    const uint64_t d_create = (seg_f > bc.created_frame)
                        ? (seg_f - bc.created_frame)
                        : (bc.created_frame - seg_f);
                    const bool closing_seam = res.is_closed_loop && (k + 1 == n_raw_segs) &&
                        (bc.created_frame <= 120 || bc.created_frame + 120 >= max_raw_wp_frame);
                    if (d_create > 140 && !closing_seam) {
                        continue;
                    }
                }
            }
            const Eigen::Vector2d a = utils::siValue(raw_waypoints[k].position);
            const Eigen::Vector2d b = utils::siValue(raw_waypoints[(k + 1) % n_raw].position);
            const Eigen::Vector2d ab = b - a;
            const double len = ab.norm();
            if (len <= 1.0e-4) {
                continue;
            }
            const double t = (p_c - a).dot(ab) / (len * len);
            const double min_t = (!res.is_closed_loop && k == 0) ? -0.25 : -0.15;
            const double max_t = (!res.is_closed_loop && k + 1 == n_raw_segs) ? 1.15 : 1.15;
            if (t < min_t || t > max_t) {
                continue;
            }
            const double clamped_t = std::clamp(t, 0.0, 1.0);
            const Eigen::Vector2d proj = a + clamped_t * ab;
            const double dist = (p_c - proj).norm();
            if (dist < best_dist_m) {
                best_dist_m = dist;
                best_station_s = raw_cum_s[k] + t * len;
                const Eigen::Vector2d tan_dir = ab / len;
                const Eigen::Vector2d left_normal(-tan_dir.y(), tan_dir.x());
                best_signed_lat = (p_c - proj).dot(left_normal);
                valid_proj = true;
            }
        }

        if (!valid_proj || best_dist_m > max_corridor_half_w || best_dist_m < 0.35) {
            continue;
        }

        // Only resolve Unknown side from centerline projection; never flip a confident Blue/Yellow cone
        // onto the opposite colored rail unless neighborhood evidence already flagged a color conflict.
        if (bc.assigned_side == BoundarySide::Unknown) {
            bc.assigned_side = (best_signed_lat >= 0.0)
                ? BoundarySide::Left
                : BoundarySide::Right;
            if (bc.assigned_side == BoundarySide::Left) {
                bc.left_probability = std::max(bc.left_probability, 0.72);
                bc.right_probability = 1.0 - bc.left_probability;
            } else {
                bc.right_probability = std::max(bc.right_probability, 0.72);
                bc.left_probability = 1.0 - bc.right_probability;
            }
            bc.color_reclassified =
                does_raw_color_conflict_with_side(bc.raw_color, bc.assigned_side);
        }

        if (bc.assigned_side == BoundarySide::Left && best_signed_lat >= -0.25) {
            ordered_left.push_back(OrderedBoundaryCone{
                .station_s = best_station_s,
                .cone = bc
            });
        } else if (bc.assigned_side == BoundarySide::Right && best_signed_lat <= 0.25) {
            ordered_right.push_back(OrderedBoundaryCone{
                .station_s = best_station_s,
                .cone = bc
            });
        }
    }

    std::ranges::sort(ordered_left, [](const OrderedBoundaryCone& a, const OrderedBoundaryCone& b) {
        return a.station_s < b.station_s;
    });
    std::ranges::sort(ordered_right, [](const OrderedBoundaryCone& a, const OrderedBoundaryCone& b) {
        return a.station_s < b.station_s;
    });

    res.left_boundary.reserve(ordered_left.size());
    for (const OrderedBoundaryCone& obc : ordered_left) {
        res.left_boundary.push_back(obc.cone);
    }
    res.right_boundary.reserve(ordered_right.size());
    for (const OrderedBoundaryCone& obc : ordered_right) {
        res.right_boundary.push_back(obc.cone);
    }

    size_t reclassified_count = 0;
    for (const BoundaryCone& bc : res.boundary_cones) {
        if (bc.color_reclassified) {
            ++reclassified_count;
        }
    }
    res.diagnostics.reclassified_cones_count = reclassified_count;
    res.diagnostics.left_boundary_cones_count = res.left_boundary.size();
    res.diagnostics.right_boundary_cones_count = res.right_boundary.size();

    // 6. Relax staggered midpoints and fit nonperiodic (partial track) or periodic (closed track) cubic spline.
    res.selected_waypoints = smooth_and_downsample_waypoints(
        std::move(raw_waypoints),
        res.is_closed_loop,
        this->config_
    );

    if (res.is_closed_loop && res.selected_waypoints.size() < 3) {
        res.is_closed_loop = false;
    }

    res.centerline_points.reserve(res.selected_waypoints.size());
    std::vector<utils::Length> knot_widths;
    knot_widths.reserve(res.selected_waypoints.size());
    for (const CenterlineWaypoint& wp : res.selected_waypoints) {
        res.centerline_points.push_back(wp.position);
        knot_widths.push_back(wp.track_width);
    }

    if (res.is_closed_loop) {
        res.spline = fit_periodic_cubic_spline(
            res.centerline_points,
            knot_widths,
            this->config_.spline_sample_step
        );
        res.status = TrackReconstructionStatus::ClosedLoopTrack;
    } else {
        res.spline = fit_nonperiodic_cubic_spline(
            res.centerline_points,
            knot_widths,
            this->config_.spline_sample_step
        );
        res.status = res.spline.valid()
            ? TrackReconstructionStatus::PartialTrack
            : TrackReconstructionStatus::InsufficientCones;
    }

    res.diagnostics.status = res.status;
    res.diagnostics.is_closed_loop = res.is_closed_loop;
    res.diagnostics.selected_waypoints_count = res.selected_waypoints.size();
    res.diagnostics.spline_arc_length = res.spline.total_arc_length;
    res.diagnostics.max_abs_curvature = res.spline.max_abs_curvature;
    res.diagnostics.rms_curvature = res.spline.rms_curvature;

    const auto t1 = std::chrono::steady_clock::now();
    res.diagnostics.compute_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    this->latest_result_ = res;
    return res;
}

} // namespace planning

#include "planning/track_reconstructor_internal.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <span>
#include <vector>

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

// Geometric side evidence from vehicle trajectory / observation history, distinguishing
// curvature-immune abeam poses from curvature-biased forward-looking observations.
struct PositionSideEvidence {
    double left_probability{0.5};
    bool is_abeam{false};
};

// Computes spatial position-based Left boundary probability $P_{\text{pos}}(\text{Left})$ from abeam
// trajectory poses when available, falling back to close-range forward vehicle-frame observations.
[[nodiscard]] std::optional<PositionSideEvidence> compute_position_left_probability(
    const mapping::GlobalLandmark& lm,
    std::span<const odometry::TrajectoryNode> trajectory,
    const TrackReconstructorConfig& config
) noexcept {
    const double lat_scale_m = std::max(0.15, utils::siValue(config.trajectory_lateral_scale));
    const double max_reliable_longitudinal_m =
        std::max(1.0, utils::siValue(config.max_reliable_longitudinal_range));

    const BoundaryClassifierConfig& clf = config.classifier;
    // 1. Project relative to the longitudinally closest abeam trajectory pose when available.
    // Abeam poses ($|x_v| \approx 0$) are immune to forward curvature lateral bias $\Delta y \approx x_v^2 / (2 R)$
    // that occurs in forward-looking camera observations around tight hairpins.
    if (!trajectory.empty()) {
        const double max_dist_m = utils::siValue(config.max_trajectory_association_dist);
        const double abeam_max_x_m =
            std::min(utils::siValue(clf.abeam_max_x), max_reliable_longitudinal_m);
        double best_score = 1.0e30;
        double best_y_v = 0.0;
        bool found_abeam_pose = false;

        for (const odometry::TrajectoryNode& node : trajectory) {
            if (lm.created_frame > 0 &&
                node.frame_index.value > lm.created_frame + config.pass1_entry_window_frames) {
                continue;
            }
            const utils::Position2d local_pt =
                node.world_from_vehicle.inverse_transform_point(lm.position);
            const double x_v = utils::siValue(utils::x(local_pt));
            const double y_v = utils::siValue(utils::y(local_pt));
            if (std::abs(x_v) > abeam_max_x_m || std::abs(y_v) > max_dist_m) {
                continue;
            }
            const double score =
                clf.abeam_longitudinal_weight * x_v * x_v +
                clf.abeam_lateral_weight * y_v * y_v;
            if (score < best_score) {
                best_score = score;
                best_y_v = y_v;
                found_abeam_pose = true;
            }
        }

        if (found_abeam_pose) {
            return PositionSideEvidence{
                .left_probability = sigmoid(best_y_v / lat_scale_m),
                .is_abeam = true
            };
        }
    }

    // 2. Fall back to close-range vehicle-frame observation history for cones ahead of the trajectory.
    if (!lm.observation_history.empty()) {
        const double min_pre_abeam_x_m = utils::siValue(clf.pre_abeam_min_x);
        double sum_y_m = 0.0;
        double sum_w = 0.0;
        for (const auto& rec : lm.observation_history) {
            const double x_v = utils::siValue(utils::x(rec.local_observation.position));
            const double y_v = utils::siValue(utils::y(rec.local_observation.position));
            if (std::isfinite(x_v) &&
                std::isfinite(y_v) &&
                x_v >= min_pre_abeam_x_m &&
                x_v <= max_reliable_longitudinal_m &&
                std::abs(y_v) <= max_reliable_longitudinal_m) {
                const double w = 1.0 / (1.0 + clf.pre_abeam_distance_decay * x_v * x_v);
                sum_y_m += w * y_v;
                sum_w += w;
            }
        }
        if (sum_w > 1.0e-6) {
            return PositionSideEvidence{
                .left_probability = sigmoid((sum_y_m / sum_w) / lat_scale_m),
                .is_abeam = false
            };
        }
    }

    return std::nullopt;
}

// Evaluates local 2D rail-and-gate neighborhood geometry around cone_idx to estimate $P_{\text{neigh}}(\text{Left})$.
// This resolves Unknown/Orange gate cones and detects misclassified Blue/Yellow cones even without a trajectory.
[[nodiscard]] std::optional<double> compute_neighborhood_left_probability(
    size_t cone_idx,
    std::span<const Eigen::Vector2d> coords_m,
    std::span<const double> raw_color_left_probs,
    std::span<const std::optional<PositionSideEvidence>> pos_evidences,
    const TrackReconstructorConfig& config
) noexcept {
    const size_t n = coords_m.size();
    if (n < 4) {
        return std::nullopt;
    }

    const BoundaryClassifierConfig& clf = config.classifier;
    const double neigh_min_m = utils::siValue(clf.neighborhood_min_dist);
    const double neigh_max_m = utils::siValue(config.max_track_width);
    const double interior_max_m = utils::siValue(clf.neighborhood_interior_max_dist);
    const double ep_min_step_m = utils::siValue(clf.neighborhood_endpoint_min_step);
    const double ep_max_dist_m = utils::siValue(clf.neighborhood_endpoint_max_dist);
    const double opp_min_w_m = utils::siValue(clf.neighborhood_opposite_min_width);
    const double opp_max_w_m = utils::siValue(clf.neighborhood_opposite_max_width);

    const Eigen::Vector2d& p_i = coords_m[cone_idx];

    // Collect nearby cones within rail/cross-track neighborhood [neigh_min_m, max_track_width].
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
        if (dist < neigh_min_m || dist > neigh_max_m) {
            continue;
        }
        double prior = raw_color_left_probs[j];
        // Only fuse curvature-immune abeam position evidence into neighbor priors.
        if (pos_evidences[j].has_value() && pos_evidences[j]->is_abeam) {
            prior = sigmoid(
                clf.neighborhood_prior_color_weight * logit(prior) +
                clf.neighborhood_prior_pos_weight * logit(pos_evidences[j]->left_probability)
            );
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
            if (na.dist <= interior_max_m && nb.dist <= interior_max_m) {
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
            if (n_near.dist <= ep_max_dist_m &&
                dist_12 >= ep_min_step_m &&
                dist_12 <= ep_max_dist_m) {
                const Eigen::Vector2d d1 = n_near.rel / n_near.dist;
                const Eigen::Vector2d d2 = step_12 / dist_12;
                const double c = d1.dot(d2);
                if (c > cos_collinear) {
                    cos_collinear = c;
                    rail_axis = (d1 + d2).normalized();
                }
            }

            if (cos_collinear < clf.neighborhood_min_collinear_cos) {
                continue;
            }

            // Collect opposite-rail cones laterally across from the rail axis.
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
                if (lat_dist < opp_min_w_m || lat_dist > opp_max_w_m) {
                    continue;
                }
                const double along_frac = std::abs(nc.rel.dot(rail_axis)) / nc.dist;
                if (along_frac > clf.neighborhood_max_along_fraction) {
                    continue;
                }
                const double w = 1.0 - clf.neighborhood_along_weight_decay * along_frac;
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
            const double quality =
                cos_collinear *
                (clf.neighborhood_perp_quality_offset + best_perp) *
                (clf.neighborhood_contrast_quality_offset + contrast);

            if (quality > best_rail_quality && contrast > clf.neighborhood_min_contrast) {
                best_rail_quality = quality;
                const double w_same = clf.neighborhood_same_rail_blend;
                best_left_prob = std::clamp(
                    w_same * rail_mean_left + (1.0 - w_same) * (1.0 - opp_mean_left),
                    clf.neighborhood_prob_clamp_min,
                    clf.neighborhood_prob_clamp_max
                );
            }
        }
    }

    if (best_rail_quality > 0.0) {
        return best_left_prob;
    }
    return std::nullopt;
}

} // namespace

namespace detail {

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
            cu.raw_color != perception::ConeColor::Unknown &&
            cu.raw_color == cv.raw_color &&
            (cu.raw_color == perception::ConeColor::Blue ||
             cu.raw_color == perception::ConeColor::Yellow)) {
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

} // namespace detail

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
    const BoundaryClassifierConfig& clf = config.classifier;
    if (selected_lms.size() < clf.min_confirmed_landmarks_before_fallback) {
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
    std::vector<std::optional<PositionSideEvidence>> pos_evidences(n);

    for (size_t i = 0; i < n; ++i) {
        const mapping::GlobalLandmark& lm = *selected_lms[i];
        coords_m[i] = utils::siValue(lm.position);
        raw_color_left_probs[i] = compute_color_left_probability(lm, config);
        pos_evidences[i] = compute_position_left_probability(lm, trajectory, config);
    }

    std::vector<BoundaryCone> out;
    out.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        const mapping::GlobalLandmark& lm = *selected_lms[i];
        const double p_col = raw_color_left_probs[i];
        const bool has_confident_color =
            (p_col > clf.confident_raw_color_upper || p_col < clf.confident_raw_color_lower);
        const std::optional<PositionSideEvidence>& pos_ev = pos_evidences[i];
        const bool has_abeam_pos = pos_ev.has_value() && pos_ev->is_abeam;
        const std::optional<double> p_neigh = compute_neighborhood_left_probability(
            i,
            coords_m,
            raw_color_left_probs,
            pos_evidences,
            config
        );

        double log_odds = config.color_logit_weight * logit(p_col);
        if (has_abeam_pos) {
            log_odds += config.position_logit_weight * logit(pos_ev->left_probability);
        } else if (pos_ev.has_value() && !has_confident_color) {
            // Forward-looking (pre-abeam) vehicle-frame y is curvature-biased in corners;
            // use it only to resolve Unknown/Orange cones, never to contradict Blue/Yellow cones.
            log_odds += clf.pre_abeam_position_weight_scale *
                        config.position_logit_weight *
                        logit(pos_ev->left_probability);
        }

        if (p_neigh.has_value()) {
            // Allow neighborhood geometry to override a confident raw color ONLY when either:
            //  - the cone has been passed abeam (full 2D neighborhood mapped, not a one-sided frontier), OR
            //  - no trajectory is provided (static map-only classification).
            const bool allow_color_reclassification = has_abeam_pos || trajectory.empty();
            const bool pos_corroborates_color =
                has_abeam_pos &&
                ((p_col > clf.confident_raw_color_upper &&
                  pos_ev->left_probability > clf.pos_corroboration_upper) ||
                 (p_col < clf.confident_raw_color_lower &&
                  pos_ev->left_probability < clf.pos_corroboration_lower));
            const bool strong_neigh_conflict =
                allow_color_reclassification &&
                !pos_corroborates_color &&
                ((p_col > clf.confident_raw_color_upper &&
                  *p_neigh < clf.strong_conflict_neigh_lower) ||
                 (p_col < clf.confident_raw_color_lower &&
                  *p_neigh > clf.strong_conflict_neigh_upper));
            if (strong_neigh_conflict) {
                log_odds = clf.strong_conflict_color_weight * logit(p_col) +
                           clf.strong_conflict_neigh_boost * config.neighborhood_logit_weight *
                               logit(*p_neigh) +
                           (has_abeam_pos ? config.position_logit_weight * logit(pos_ev->left_probability) : 0.0);
            } else if (allow_color_reclassification || !has_confident_color) {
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
            .color_reclassified = detail::does_raw_color_conflict_with_side(lm.color, side),
            .created_frame = lm.created_frame,
            .last_observed_frame = lm.last_observed_frame
        });
    }

    return out;
}

} // namespace planning

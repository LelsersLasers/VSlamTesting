#include "planning/track_reconstructor.hpp"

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

// Computes raw color-based Left boundary probability $P_{\text{color}}(\text{Left})$ from a cone's ColorEvidence.
[[nodiscard]] double compute_color_left_probability(
    const PlanningCone& cone,
    const TrackReconstructorConfig& config
) noexcept {
    const double w_blue = std::max(0.0, cone.color_evidence[0]);
    const double w_yellow = std::max(0.0, cone.color_evidence[1]);
    const double total_by = w_blue + w_yellow;

    if (total_by > 1.0e-3) {
        const double alpha = std::max(0.01, config.color_dirichlet_prior);
        return (w_blue + alpha) / (total_by + 2.0 * alpha);
    }

    switch (cone.color) {
        case utils::ConeColor::Blue:
            return config.default_color_confidence;
        case utils::ConeColor::Yellow:
            return 1.0 - config.default_color_confidence;
        case utils::ConeColor::Orange:
        case utils::ConeColor::BigOrange:
        case utils::ConeColor::Unknown:
            return 0.5;
    }
    return 0.5;
}

// Geometric side evidence from vehicle trajectory / pre-abeam lateral offset, distinguishing
// curvature-immune abeam poses from curvature-biased forward-looking observations.
struct PositionSideEvidence {
    double left_probability{0.5};
    bool is_abeam{false};
};

// Computes spatial position-based Left boundary probability $P_{\text{pos}}(\text{Left})$ from abeam
// trajectory poses when available, falling back to close-range forward vehicle-frame lateral offset.
[[nodiscard]] std::optional<PositionSideEvidence> compute_position_left_probability(
    const PlanningCone& cone,
    std::span<const TrajectoryPose> trajectory,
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

        for (const TrajectoryPose& node : trajectory) {
            if (cone.created_frame > 0 &&
                node.frame_index.value > cone.created_frame + config.pass1_entry_window_frames) {
                continue;
            }
            const utils::Position2d local_pt =
                node.world_from_vehicle.inverse_transform_point(cone.position);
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

    // 2. Fall back to close-range vehicle-frame lateral offset for cones ahead of the trajectory.
    if (cone.pre_abeam_lateral_y_m.has_value()) {
        return PositionSideEvidence{
            .left_probability = sigmoid(*cone.pre_abeam_lateral_y_m / lat_scale_m),
            .is_abeam = false
        };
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

std::vector<BoundaryCone> separate_boundary_cones(
    std::span<const PlanningCone> cones,
    std::span<const TrajectoryPose> trajectory,
    const TrackReconstructorConfig& config
) {
    // Filter to Confirmed cones first; fall back to all active cones if fewer than min_confirmed exist.
    std::vector<const PlanningCone*> selected_cones;
    selected_cones.reserve(cones.size());
    for (const PlanningCone& cone : cones) {
        if (cone.confirmed) {
            selected_cones.push_back(&cone);
        }
    }
    const BoundaryClassifierConfig& clf = config.classifier;
    if (selected_cones.size() < clf.min_confirmed_landmarks_before_fallback) {
        selected_cones.clear();
        for (const PlanningCone& cone : cones) {
            selected_cones.push_back(&cone);
        }
    }

    const size_t n = selected_cones.size();
    std::vector<Eigen::Vector2d> coords_m(n);
    std::vector<double> raw_color_left_probs(n, 0.5);
    std::vector<std::optional<PositionSideEvidence>> pos_evidences(n);

    for (size_t i = 0; i < n; ++i) {
        const PlanningCone& cone = *selected_cones[i];
        coords_m[i] = utils::siValue(cone.position);
        raw_color_left_probs[i] = compute_color_left_probability(cone, config);
        pos_evidences[i] = compute_position_left_probability(cone, trajectory, config);
    }

    std::vector<BoundaryCone> out;
    out.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        const PlanningCone& cone = *selected_cones[i];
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
            .landmark_id = cone.id,
            .position = cone.position,
            .raw_color = cone.color,
            .assigned_side = side,
            .left_probability = p_left,
            .right_probability = p_right,
            .color_reclassified = does_raw_color_conflict_with_side(cone.color, side),
            .is_local_extension = cone.is_local_extension,
            .created_frame = cone.created_frame,
            .last_observed_frame = cone.last_observed_frame
        });
    }

    return out;
}

} // namespace planning

#include "odometry/se2_solvers.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>
#include <vector>

#include <Eigen/Core>

namespace odometry {

namespace {

[[nodiscard]] ConsensusHypothesis score_pose_hypothesis(
    std::span<const ConeCorrespondence> correspondences,
    const geometry::Pose2d& candidate_pose,
    double consensus_mahalanobis_gate,
    const camera::ConeNoiseModelConfig& noise_model,
    const PitchDecouplingConfig& pitch_cfg,
    double pitch_beta_per_m = 0.0
) {
    ConsensusHypothesis hyp;
    hyp.pose = candidate_pose;
    hyp.inliers.reserve(correspondences.size());

    const double gate_sq = consensus_mahalanobis_gate * consensus_mahalanobis_gate;
    double total_cost = 0.0;

    for (size_t i = 0; i < correspondences.size(); ++i) {
        const Se2ResidualEvaluation eval = evaluate_pitch_compensated_residual(
            correspondences[i],
            candidate_pose,
            pitch_beta_per_m,
            noise_model,
            pitch_cfg
        );
        const double d2 = eval.mahalanobis_distance * eval.mahalanobis_distance;
        if (eval.mahalanobis_distance <= consensus_mahalanobis_gate) {
            hyp.inliers.push_back(i);
            total_cost += d2;
        } else {
            total_cost += gate_sq;
        }
    }

    hyp.truncated_cost = total_cost;
    return hyp;
}

[[nodiscard]] bool is_better_hypothesis(
    const ConsensusHypothesis& cand,
    const ConsensusHypothesis& best
) noexcept {
    return (cand.inliers.size() > best.inliers.size()) ||
           (cand.inliers.size() == best.inliers.size() &&
            cand.truncated_cost < best.truncated_cost);
}

} // namespace

std::optional<geometry::Pose2d> solve_nonholonomic_se2(
    std::span<const ConeCorrespondence> correspondences,
    std::span<const size_t> subset_indices,
    double tentative_track_weight,
    const camera::ConeNoiseModelConfig& noise_model
) {
    const std::vector<size_t> active_indices =
        resolve_active_indices(correspondences.size(), subset_indices);
    if (!has_nondegenerate_point_spread(correspondences, active_indices)) {
        return std::nullopt;
    }

    struct WeightedSample {
        Eigen::Vector2d p_m{};
        Eigen::Vector2d q_m{};
        double w_x{1.0};
        double w_y{1.0};
        double mean_x_m{1.0};
    };
    std::vector<WeightedSample> samples;
    samples.reserve(active_indices.size());

    // 1. Estimate yaw step $\Delta\psi$ from decoupled lateral displacements $q_{i,y} - p_{i,y} \approx \bar{x}_i\,\Delta\psi$:
    // $$ \Delta\psi = \frac{\sum_{i} w_{y,i}\,\bar{x}_i\,(q_{i,y} - p_{i,y})}{\sum_{i} w_{y,i}\,\bar{x}_i^2} $$
    double sum_wy_xx = 0.0;
    double sum_wy_xy = 0.0;

    for (size_t idx : active_indices) {
        const ConeCorrespondence& c = correspondences[idx];
        const Eigen::Vector2d p_m = utils::siValue(c.curr_observation.position);
        const Eigen::Vector2d q_m = utils::siValue(c.prev_observation.position);
        const DecoupledVariances vars = compute_decoupled_variances(c, noise_model);
        const double state_factor = (c.track_state == tracking::TrackState::Confirmed)
            ? 1.0
            : tentative_track_weight;
        const double w_x = state_factor / vars.var_x_m2;
        const double w_y = state_factor / vars.var_y_m2;

        sum_wy_xx += w_y * vars.mean_x_m * vars.mean_x_m;
        sum_wy_xy += w_y * vars.mean_x_m * (q_m.y() - p_m.y());
        samples.push_back(WeightedSample{
            .p_m = p_m,
            .q_m = q_m,
            .w_x = w_x,
            .w_y = w_y,
            .mean_x_m = vars.mean_x_m
        });
    }
    if (sum_wy_xx <= 1.0e-12) {
        return std::nullopt;
    }

    double delta_yaw_rad = sum_wy_xy / sum_wy_xx;
    double cs = std::cos(delta_yaw_rad);
    double sn = std::sin(delta_yaw_rad);

    // 2. Estimate forward displacement $\Delta x$ from rotation-compensated longitudinal shifts:
    // $$ \Delta x = \frac{\sum_{i} w_{x,i}\,\bigl(q_{i,x} - (p_{i,x}\cos\Delta\psi - p_{i,y}\sin\Delta\psi)\bigr)}{\sum_{i} w_{x,i}} $$
    double sum_wx = 0.0;
    double sum_wx_dx = 0.0;
    for (const WeightedSample& s : samples) {
        const double rotated_px = cs * s.p_m.x() - sn * s.p_m.y();
        sum_wx += s.w_x;
        sum_wx_dx += s.w_x * (s.q_m.x() - rotated_px);
    }
    if (sum_wx <= 1.0e-12) {
        return std::nullopt;
    }

    double delta_x_m = sum_wx_dx / sum_wx;

    // 3. Perform one Gauss-Newton correction on $(\Delta\psi, \Delta x)$ accounting for circular-arc
    // lateral displacement $\Delta y = \frac{1}{2}\Delta x\Delta\psi$ and exact trigonometric lever arms.
    double sum_wy_ll = 0.0;
    double sum_wy_lr = 0.0;
    for (const WeightedSample& s : samples) {
        const double lever_m = cs * s.p_m.x() - sn * s.p_m.y() + 0.5 * delta_x_m;
        const double pred_y_m =
            sn * s.p_m.x() + cs * s.p_m.y() + 0.5 * delta_x_m * delta_yaw_rad;
        sum_wy_ll += s.w_y * lever_m * lever_m;
        sum_wy_lr += s.w_y * lever_m * (s.q_m.y() - pred_y_m);
    }
    if (sum_wy_ll > 1.0e-12) {
        delta_yaw_rad += sum_wy_lr / sum_wy_ll;
        cs = std::cos(delta_yaw_rad);
        sn = std::sin(delta_yaw_rad);

        sum_wx_dx = 0.0;
        for (const WeightedSample& s : samples) {
            const double rotated_px = cs * s.p_m.x() - sn * s.p_m.y();
            sum_wx_dx += s.w_x * (s.q_m.x() - rotated_px);
        }
        delta_x_m = sum_wx_dx / sum_wx;
    }

    return geometry::make_circular_arc_step(
        utils::length(delta_x_m),
        utils::angle(delta_yaw_rad)
    );
}

ConsensusHypothesis find_consensus_inliers(
    std::span<const ConeCorrespondence> correspondences,
    double tentative_track_weight,
    const camera::ConeNoiseModelConfig& noise_model,
    const PitchDecouplingConfig& pitch_cfg,
    const ConsensusConfig& consensus_cfg
) {
    // Rank candidate indices by descending precision priority so the most reliable cones generate hypotheses.
    std::vector<size_t> ranked_indices(correspondences.size());
    std::iota(ranked_indices.begin(), ranked_indices.end(), 0);
    std::ranges::sort(ranked_indices, [&](size_t a, size_t b) {
        return correspondences[a].consensus_priority > correspondences[b].consensus_priority;
    });

    const size_t pool_size =
        std::min(ranked_indices.size(), consensus_cfg.max_consensus_candidates);
    const double min_baseline_m = utils::siValue(consensus_cfg.min_pair_baseline);
    const double max_mismatch_m = utils::siValue(consensus_cfg.max_pair_distance_mismatch);

    ConsensusHypothesis best_hyp;

    // Evaluate all well-separated 2-point minimal subsets from the top-weighted pool using non-holonomic SE(2).
    for (size_t idx_a = 0; idx_a < pool_size; ++idx_a) {
        const size_t i = ranked_indices[idx_a];
        const Eigen::Vector2d p_i = utils::siValue(correspondences[i].curr_observation.position);
        const Eigen::Vector2d q_i = utils::siValue(correspondences[i].prev_observation.position);

        for (size_t idx_b = idx_a + 1; idx_b < pool_size; ++idx_b) {
            const size_t j = ranked_indices[idx_b];
            const Eigen::Vector2d p_j = utils::siValue(correspondences[j].curr_observation.position);
            const Eigen::Vector2d q_j = utils::siValue(correspondences[j].prev_observation.position);

            const double dist_curr = (p_i - p_j).norm();
            const double dist_prev = (q_i - q_j).norm();
            if (dist_curr < min_baseline_m ||
                std::abs(dist_curr - dist_prev) > max_mismatch_m) {
                continue;
            }

            const size_t pair_indices[2] = {i, j};
            const std::optional<geometry::Pose2d> pair_pose = solve_nonholonomic_se2(
                correspondences,
                pair_indices,
                tentative_track_weight,
                noise_model
            );
            if (!pair_pose.has_value()) {
                continue;
            }

            ConsensusHypothesis cand = score_pose_hypothesis(
                correspondences,
                *pair_pose,
                consensus_cfg.consensus_mahalanobis_gate,
                noise_model,
                pitch_cfg
            );
            if (is_better_hypothesis(cand, best_hyp)) {
                best_hyp = std::move(cand);
            }
        }
    }

    // Also evaluate the full-set decoupled non-holonomic solution as a candidate hypothesis.
    if (std::optional<geometry::Pose2d> full_pose = solve_nonholonomic_se2(
            correspondences,
            {},
            tentative_track_weight,
            noise_model
        )) {
        const PitchDecoupledLongitudinal full_pitch = solve_pitch_decoupled_longitudinal(
            correspondences,
            ranked_indices,
            utils::siValue(full_pose->yaw),
            tentative_track_weight,
            noise_model,
            pitch_cfg
        );
        if (utils::siValue(pitch_cfg.pitch_coupling_sigma) > 0.0 &&
            ranked_indices.size() >= pitch_cfg.pitch_decoupling_min_correspondences) {
            *full_pose = geometry::make_circular_arc_step(
                utils::length(full_pitch.delta_x_m),
                full_pose->yaw
            );
        }
        ConsensusHypothesis full_cand = score_pose_hypothesis(
            correspondences,
            *full_pose,
            consensus_cfg.consensus_mahalanobis_gate,
            noise_model,
            pitch_cfg,
            full_pitch.pitch_beta_per_m
        );
        if (is_better_hypothesis(full_cand, best_hyp)) {
            best_hyp = std::move(full_cand);
        }
    }

    return best_hyp;
}

} // namespace odometry

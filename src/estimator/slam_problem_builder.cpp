#include "estimator/slam_problem_builder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include <Eigen/Core>

#include "estimator/active_window_selector.hpp"
#include "estimator/observation_factor_policy.hpp"
#include "geometry/frames.hpp"
#include "slam/factors.hpp"
#include "slam/motion_factors.hpp"
#include "slam/robust_loss.hpp"
#include "slam/variable_ids.hpp"
#include "utils/ids.hpp"

namespace estimator {

namespace {

// Returns true when any trajectory step in `(k_prev, k_curr]` crossed a tracking loss or
// relocalization discontinuity so raw odometry/kinematic factors must not bridge the span.
[[nodiscard]] bool has_odometry_chain_break(
    const std::vector<odometry::TrajectoryNode>& trajectory,
    size_t k_prev,
    size_t k_curr
) noexcept {
    for (size_t j = k_prev + 1; j <= k_curr; ++j) {
        if (trajectory[j].odometry_chain_broken ||
            trajectory[j].estimator_state == odometry::EstimatorState::Lost) {
            return true;
        }
    }
    return false;
}

// Counts active landmarks in the factor graph observed both before and at/after `split_pose_idx`.
[[nodiscard]] size_t count_landmarks_bridging_pose_split(
    const std::vector<mapping::GlobalLandmark>& landmarks,
    const PoseIndexLookup& pose_lookup,
    const std::vector<uint8_t>& active_pose_mask,
    const slam::State& initial_state,
    size_t split_pose_idx
) noexcept {
    size_t bridging = 0;
    for (const mapping::GlobalLandmark& lm : landmarks) {
        const utils::VariableId lm_var = slam::landmark_variable_id(lm.id);
        if (!lm.is_active() || !lm_var.is_valid() || !initial_state.contains(lm_var)) {
            continue;
        }
        bool seen_before = false;
        bool seen_after = false;
        for (const mapping::LandmarkObservationRecord& rec : lm.observation_history) {
            const std::optional<size_t> k_opt = pose_lookup.find(rec.pose_id);
            if (!k_opt.has_value() || active_pose_mask[*k_opt] == 0) {
                continue;
            }
            if (*k_opt < split_pose_idx) {
                seen_before = true;
            } else {
                seen_after = true;
            }
            if (seen_before && seen_after) {
                ++bridging;
                break;
            }
        }
    }
    return bridging;
}

// Builds a diagonal $3 \times 3$ fallback relative-pose covariance matrix.
[[nodiscard]] Eigen::Matrix3d build_fallback_relative_covariance(
    const BackbonePolicyConfig& backbone
) noexcept {
    const double trans_sigma_m =
        std::max(1.0e-4, utils::siValue(backbone.fallback_rel_trans_sigma));
    const double yaw_sigma_rad =
        std::max(1.0e-4, utils::siValue(backbone.fallback_rel_yaw_sigma));

    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    cov(0, 0) = trans_sigma_m * trans_sigma_m;
    cov(1, 1) = trans_sigma_m * trans_sigma_m;
    cov(2, 2) = yaw_sigma_rad * yaw_sigma_rad;
    return cov;
}

// Regularizes a $3 \times 3$ relative pose covariance so it is strictly symmetric positive-definite.
[[nodiscard]] Eigen::Matrix3d sanitize_relative_covariance(
    const Eigen::Matrix3d& raw_cov,
    const BackbonePolicyConfig& backbone
) noexcept {
    if (!raw_cov.allFinite() || raw_cov.isZero(1.0e-12)) {
        return build_fallback_relative_covariance(backbone);
    }

    Eigen::Matrix3d sym = 0.5 * (raw_cov + raw_cov.transpose());
    sym(0, 0) = std::max(1.0e-6, sym(0, 0));
    sym(1, 1) = std::max(1.0e-6, sym(1, 1));
    sym(2, 2) = std::max(1.0e-7, sym(2, 2));
    return sym;
}

// Selects the non-double-counting $3 \times 3$ covariance for an unconstrained/weakly-constrained step $(k-1 \to k)$.
[[nodiscard]] Eigen::Matrix3d compute_non_double_counted_relative_covariance(
    const odometry::TrajectoryNode& node,
    size_t shared_multiview_count,
    const BackbonePolicyConfig& backbone
) noexcept {
    const Eigen::Matrix3d fallback_cov = build_fallback_relative_covariance(backbone);

    // When registration succeeded using additional unmapped tracks not shared as multi-view landmarks,
    // inflate registration covariance so shared cones' Fisher information is subtracted out.
    if (node.pose_observable &&
        node.inlier_count > shared_multiview_count &&
        !node.relative_covariance.is_zero(1.0e-12)) {
        const size_t unmapped_inliers = node.inlier_count - shared_multiview_count;
        const double inflation =
            static_cast<double>(node.inlier_count) /
            static_cast<double>(unmapped_inliers);
        return sanitize_relative_covariance(inflation * node.relative_covariance.matrix, backbone);
    }

    // For coasting/lost frames or degenerate narrow-spread frames where all tracks are already in the graph,
    // use at least the weak motion-continuity fallback covariance so cone information is never double-counted.
    if (!node.relative_covariance.is_zero(1.0e-12) && node.relative_covariance.all_finite()) {
        Eigen::Matrix3d cov = sanitize_relative_covariance(node.relative_covariance.matrix, backbone);
        cov(0, 0) = std::max(cov(0, 0), fallback_cov(0, 0));
        cov(1, 1) = std::max(cov(1, 1), fallback_cov(1, 1));
        cov(2, 2) = std::max(cov(2, 2), fallback_cov(2, 2));
        return cov;
    }

    return fallback_cov;
}

// Adds planar circular-arc tangent constraints and variable-dt constant-velocity smoothness priors
// when RelativePoseFactors are disabled.
void add_trajectory_motion_factors(
    const std::vector<odometry::TrajectoryNode>& trajectory,
    const std::vector<size_t>& active_pose_indices,
    const BackbonePolicyConfig& backbone,
    BuiltSlamProblem& problem
) {
    if (backbone.mode != BackboneMode::None) {
        return;
    }

    if (utils::siValue(backbone.planar_arc_lateral_sigma) > 0.0) {
        for (size_t m = 1; m < active_pose_indices.size(); ++m) {
            const size_t k_prev = active_pose_indices[m - 1];
            const size_t k_curr = active_pose_indices[m];
            if (has_odometry_chain_break(trajectory, k_prev, k_curr)) {
                continue;
            }
            const utils::VariableId prev_var =
                slam::pose_variable_id(trajectory[k_prev].pose_id);
            const utils::VariableId curr_var =
                slam::pose_variable_id(trajectory[k_curr].pose_id);
            if (!prev_var.is_valid() || !curr_var.is_valid()) {
                continue;
            }
            problem.graph.emplace_factor<slam::PlanarArcMotionFactor>(
                prev_var,
                curr_var,
                backbone.planar_arc_lateral_sigma
            );
        }
    }

    if (utils::siValue(backbone.constant_velocity_lon_sigma) > 0.0 &&
        utils::siValue(backbone.constant_velocity_yaw_sigma) > 0.0) {
        for (size_t m = 2; m < active_pose_indices.size(); ++m) {
            const size_t k_i = active_pose_indices[m - 2];
            const size_t k_j = active_pose_indices[m - 1];
            const size_t k_k = active_pose_indices[m];
            if (has_odometry_chain_break(trajectory, k_i, k_k)) {
                continue;
            }
            const utils::VariableId p_i = slam::pose_variable_id(trajectory[k_i].pose_id);
            const utils::VariableId p_j = slam::pose_variable_id(trajectory[k_j].pose_id);
            const utils::VariableId p_k = slam::pose_variable_id(trajectory[k_k].pose_id);
            if (!p_i.is_valid() || !p_j.is_valid() || !p_k.is_valid()) {
                continue;
            }

            utils::Duration dt_prev =
                trajectory[k_j].timestamp - trajectory[k_i].timestamp;
            utils::Duration dt_curr =
                trajectory[k_k].timestamp - trajectory[k_j].timestamp;
            if (utils::siValue(dt_prev) <= 1.0e-6 || utils::siValue(dt_curr) <= 1.0e-6) {
                if (trajectory[k_j].frame_index <= trajectory[k_i].frame_index ||
                    trajectory[k_k].frame_index <= trajectory[k_j].frame_index) {
                    continue;
                }
                dt_prev = utils::duration(static_cast<double>(
                    trajectory[k_j].frame_index.value - trajectory[k_i].frame_index.value
                ));
                dt_curr = utils::duration(static_cast<double>(
                    trajectory[k_k].frame_index.value - trajectory[k_j].frame_index.value
                ));
            }

            problem.graph.emplace_factor<slam::ConstantVelocityMotionFactor>(
                p_i,
                p_j,
                p_k,
                dt_prev,
                dt_curr,
                backbone.constant_velocity_lon_sigma,
                backbone.constant_velocity_yaw_sigma
            );
        }
    }
}

// Computes the single-step differential-backbone covariance for node `curr_node`.
[[nodiscard]] Eigen::Matrix3d compute_differential_backbone_step_covariance(
    const odometry::TrajectoryNode& curr_node,
    const BackbonePolicyConfig& backbone,
    const WindowingConfig& windowing,
    bool closed_loop_anchored
) noexcept {
    if (!curr_node.pose_observable ||
        !curr_node.relative_covariance.all_finite() ||
        curr_node.relative_covariance.is_zero(1.0e-12)) {
        return build_fallback_relative_covariance(backbone);
    }
    const double min_trans_var_m2 =
        utils::siValue(backbone.differential_min_trans_var);
    const double min_yaw_var_rad2 =
        utils::siValue(backbone.differential_min_yaw_var);
    const double base_max_yaw_var_rad2 =
        utils::siValue(backbone.differential_max_yaw_var);
    const double max_yaw_var = closed_loop_anchored
        ? std::max(base_max_yaw_var_rad2, utils::siValue(windowing.closed_loop_max_yaw_var))
        : base_max_yaw_var_rad2;

    const Eigen::Matrix3d raw_sym =
        0.5 * (curr_node.relative_covariance.matrix + curr_node.relative_covariance.matrix.transpose());
    const double raw_vx = std::max(1.0e-12, raw_sym(0, 0));
    const double raw_vy = std::max(1.0e-12, raw_sym(1, 1));
    const double raw_vpsi = std::max(1.0e-12, raw_sym(2, 2));

    const double target_vx = std::max(min_trans_var_m2, raw_vx);
    const double target_vy = std::max(min_trans_var_m2, raw_vy);
    const double target_vpsi = std::clamp(raw_vpsi, min_yaw_var_rad2, max_yaw_var);

    // Rescale symmetrically $S \Sigma S$ to preserve valid off-diagonal $(x, y, \psi)$ correlations and SPDness.
    const Eigen::Vector3d scale(
        std::sqrt(target_vx / raw_vx),
        std::sqrt(target_vy / raw_vy),
        std::sqrt(target_vpsi / raw_vpsi)
    );
    Eigen::Matrix3d rel_cov =
        (scale.asDiagonal() * raw_sym * scale.asDiagonal()).eval();
    rel_cov = 0.5 * (rel_cov + rel_cov.transpose());
    return rel_cov;
}

// Adds RelativePoseFactors between consecutive active poses according to the configured backbone mode.
void add_relative_pose_factors(
    const std::vector<odometry::TrajectoryNode>& trajectory,
    const std::vector<size_t>& active_pose_indices,
    const std::vector<PoseMultiviewSummary>& multiview_per_pose,
    const BackbonePolicyConfig& backbone,
    const WindowingConfig& windowing,
    bool use_differential_backbone,
    bool closed_loop_anchored,
    BuiltSlamProblem& problem
) {
    if (backbone.mode == BackboneMode::None) {
        return;
    }

    const std::shared_ptr<const slam::RobustLoss> rel_loss =
        (backbone.huber_relative_pose_threshold > 0.0)
            ? std::make_shared<const slam::HuberLoss>(backbone.huber_relative_pose_threshold)
            : nullptr;

    for (size_t m = 1; m < active_pose_indices.size(); ++m) {
        const size_t k_prev = active_pose_indices[m - 1];
        const size_t k_curr = active_pose_indices[m];
        if (has_odometry_chain_break(trajectory, k_prev, k_curr)) {
            continue;
        }
        const odometry::TrajectoryNode& prev_node = trajectory[k_prev];
        const odometry::TrajectoryNode& curr_node = trajectory[k_curr];
        const utils::VariableId prev_var = slam::pose_variable_id(prev_node.pose_id);
        const utils::VariableId curr_var = slam::pose_variable_id(curr_node.pose_id);
        if (!prev_var.is_valid() || !curr_var.is_valid()) {
            continue;
        }

        // Compose intermediate relative motions when connecting strided historical keyframes (k_curr > k_prev + 1).
        if (k_curr > k_prev + 1) {
            geometry::Pose2d composed_rel = geometry::Pose2d::identity();
            Eigen::Matrix3d composed_cov = Eigen::Matrix3d::Zero();
            for (size_t j = k_prev + 1; j <= k_curr; ++j) {
                const Eigen::Matrix3d step_cov = use_differential_backbone
                    ? compute_differential_backbone_step_covariance(
                          trajectory[j],
                          backbone,
                          windowing,
                          closed_loop_anchored
                      )
                    : sanitize_relative_covariance(trajectory[j].relative_covariance.matrix, backbone);
                composed_cov = geometry::propagate_pose_covariance(
                    composed_rel,
                    composed_cov,
                    trajectory[j].relative_motion,
                    step_cov
                );
                composed_rel = composed_rel.compose(trajectory[j].relative_motion);
            }
            problem.graph.emplace_factor<slam::RelativePoseFactor>(
                prev_var,
                curr_var,
                composed_rel,
                sanitize_relative_covariance(composed_cov, backbone),
                rel_loss
            );
            ++problem.relative_pose_factor_count;
            continue;
        }

        if (use_differential_backbone) {
            const Eigen::Matrix3d rel_cov = compute_differential_backbone_step_covariance(
                curr_node,
                backbone,
                windowing,
                closed_loop_anchored
            );
            problem.graph.emplace_factor<slam::RelativePoseFactor>(
                prev_var,
                curr_var,
                curr_node.relative_motion,
                rel_cov,
                rel_loss
            );
            ++problem.relative_pose_factor_count;
            continue;
        }

        if (backbone.mode == BackboneMode::AlwaysRaw) {
            const Eigen::Matrix3d rel_cov =
                sanitize_relative_covariance(curr_node.relative_covariance.matrix, backbone);
            problem.graph.emplace_factor<slam::RelativePoseFactor>(
                prev_var,
                curr_var,
                curr_node.relative_motion,
                rel_cov,
                rel_loss
            );
            ++problem.relative_pose_factor_count;
            continue;
        }

        // UnconstrainedOnly: skip RelativePoseFactor when shared multi-view landmarks already
        // constrain pose progression with non-degenerate spatial spread (zero cone double counting).
        const size_t shared_mv = count_shared_landmarks(
            multiview_per_pose[k_prev],
            multiview_per_pose[k_curr]
        );
        const utils::Length mv_spread =
            geometry::compute_rms_point_spread(multiview_per_pose[k_curr].local_positions_m);
        const bool well_constrained_by_cones =
            (shared_mv >= backbone.min_shared_multiview_landmarks) &&
            (mv_spread >= backbone.min_multiview_spatial_spread);

        if (well_constrained_by_cones) {
            continue;
        }

        const Eigen::Matrix3d rel_cov = compute_non_double_counted_relative_covariance(
            curr_node,
            shared_mv,
            backbone
        );
        problem.graph.emplace_factor<slam::RelativePoseFactor>(
            prev_var,
            curr_var,
            curr_node.relative_motion,
            rel_cov,
            rel_loss
        );
        ++problem.relative_pose_factor_count;
    }
}

} // namespace

BuiltSlamProblem build_slam_problem(
    const std::vector<odometry::TrajectoryNode>& trajectory,
    const std::vector<mapping::GlobalLandmark>& landmarks,
    const SlamBackendConfig& config,
    const SlamBuildContext& context
) {
    BuiltSlamProblem problem;
    if (trajectory.empty()) {
        return problem;
    }

    const PoseIndexLookup pose_lookup(trajectory);
    const std::vector<uint8_t> active_pose_mask = select_active_pose_mask(
        trajectory,
        landmarks,
        pose_lookup,
        config.windowing,
        config.cadence,
        config.observation.max_cone_factor_variance,
        context
    );

    std::vector<size_t> active_pose_indices;
    active_pose_indices.reserve(trajectory.size());
    for (size_t k = 0; k < trajectory.size(); ++k) {
        if (active_pose_mask[k] != 0) {
            active_pose_indices.push_back(k);
        }
    }
    if (active_pose_indices.empty()) {
        return problem;
    }

    problem.initial_state.reserve(active_pose_indices.size() + landmarks.size());

    // 1. Initialize active SE(2) pose variables (anchored at Pose 0, warm-started when available).
    geometry::Pose2d rolling_pose = trajectory.front().world_from_vehicle;
    for (size_t k = 0; k < trajectory.size(); ++k) {
        const odometry::TrajectoryNode& node = trajectory[k];
        const utils::VariableId pose_var = slam::pose_variable_id(node.pose_id);
        if (k == 0) {
            rolling_pose = node.world_from_vehicle;
        } else if (context.warm_start_state != nullptr && pose_var.is_valid() &&
                   context.warm_start_state->contains(pose_var)) {
            rolling_pose = context.warm_start_state->pose(pose_var);
        } else if (node.odometry_chain_broken) {
            rolling_pose = node.world_from_vehicle;
        } else {
            rolling_pose = rolling_pose.compose(node.relative_motion);
        }

        if (active_pose_mask[k] == 0 || !pose_var.is_valid()) {
            continue;
        }

        const geometry::Pose2d init_pose =
            (k == 0 || context.warm_start_state == nullptr) ? node.world_from_vehicle : rolling_pose;
        problem.initial_state.set_pose(pose_var, init_pose);
        ++problem.pose_variable_count;
    }

    if (problem.pose_variable_count == 0) {
        return problem;
    }

    // 2. Add active 2D landmark variables and Pose2dPoint2dFactors from raw vehicle-frame observations.
    const bool use_differential_backbone =
        (config.backbone.mode == BackboneMode::DifferentialBackbone) &&
        (config.observation.depth_correlation_rho > 0.0);
    const bool need_multiview_summary =
        (config.backbone.mode == BackboneMode::UnconstrainedOnly) ||
        (config.backbone.mode == BackboneMode::DifferentialBackbone && !use_differential_backbone);
    std::vector<PoseMultiviewSummary> multiview_per_pose(
        need_multiview_summary ? trajectory.size() : 0
    );

    const LandmarkFactorCounts lm_counts = add_landmark_cone_factors(
        landmarks,
        pose_lookup,
        active_pose_mask,
        need_multiview_summary,
        config.observation,
        config.windowing,
        config.cadence,
        context,
        problem.initial_state,
        problem.graph,
        multiview_per_pose
    );
    problem.landmark_variable_count += lm_counts.landmark_variables;
    problem.prior_factor_count += lm_counts.prior_factors;
    problem.cone_factor_count += lm_counts.cone_factors;

    // 3. Anchor the first active pose to remove global SE(2) gauge freedom.
    // In closed-loop sliding-window mode when >= anchored_gauge_min_landmarks anchored map landmarks
    // already constrain the global SE(2) gauge, use a soft regularization prior on the window start pose
    // so the window can align smoothly to the map without fighting a rigid historical pin.
    const bool closed_loop_anchored = context.is_closed_loop_anchored();
    const bool map_anchors_window_gauge =
        closed_loop_anchored &&
        (active_pose_indices.front() > 0) &&
        (lm_counts.anchored_landmarks >= config.windowing.anchored_gauge_min_landmarks);
    const double prior_xy_m = std::max(
        1.0e-7,
        utils::siValue(map_anchors_window_gauge
                           ? config.windowing.closed_loop_window_prior_trans_sigma
                           : config.windowing.anchor_prior_trans_sigma)
    );
    const double prior_yaw_rad = std::max(
        1.0e-7,
        utils::siValue(map_anchors_window_gauge
                           ? config.windowing.closed_loop_window_prior_yaw_sigma
                           : config.windowing.anchor_prior_yaw_sigma)
    );
    Eigen::Matrix3d prior_cov = Eigen::Matrix3d::Zero();
    prior_cov(0, 0) = prior_xy_m * prior_xy_m;
    prior_cov(1, 1) = prior_xy_m * prior_xy_m;
    prior_cov(2, 2) = prior_yaw_rad * prior_yaw_rad;

    const odometry::TrajectoryNode& anchor_node = trajectory[active_pose_indices.front()];
    const utils::VariableId anchor_var = slam::pose_variable_id(anchor_node.pose_id);
    if (anchor_var.is_valid() && problem.initial_state.contains(anchor_var)) {
        problem.graph.emplace_factor<slam::PosePriorFactor>(
            anchor_var,
            problem.initial_state.pose(anchor_var),
            prior_cov
        );
        ++problem.prior_factor_count;
    }

    // 4. Add trajectory smoothness factors when RelativePoseFactors are disabled.
    add_trajectory_motion_factors(trajectory, active_pose_indices, config.backbone, problem);

    // 5. Add optional RelativePoseFactors according to the configured backbone policy.
    add_relative_pose_factors(
        trajectory,
        active_pose_indices,
        multiview_per_pose,
        config.backbone,
        config.windowing,
        use_differential_backbone,
        closed_loop_anchored,
        problem
    );

    // 6. Defensive gauge guard across odometry-chain breaks: if a post-break segment shares
    // fewer than 2 active landmarks with earlier poses (e.g., bridging landmarks were later pruned),
    // attach a soft PosePriorFactor so the linear system stays strictly positive-definite.
    const double soft_xy_m =
        std::max(1.0e-3, utils::siValue(config.windowing.closed_loop_window_prior_trans_sigma));
    const double soft_yaw_rad =
        std::max(1.0e-3, utils::siValue(config.windowing.closed_loop_window_prior_yaw_sigma));
    Eigen::Matrix3d soft_prior_cov = Eigen::Matrix3d::Zero();
    soft_prior_cov(0, 0) = soft_xy_m * soft_xy_m;
    soft_prior_cov(1, 1) = soft_xy_m * soft_xy_m;
    soft_prior_cov(2, 2) = soft_yaw_rad * soft_yaw_rad;

    for (size_t m = 1; m < active_pose_indices.size(); ++m) {
        const size_t k_prev = active_pose_indices[m - 1];
        const size_t k_curr = active_pose_indices[m];
        if (!has_odometry_chain_break(trajectory, k_prev, k_curr)) {
            continue;
        }
        const size_t bridging_lms = count_landmarks_bridging_pose_split(
            landmarks,
            pose_lookup,
            active_pose_mask,
            problem.initial_state,
            k_curr
        );
        if (bridging_lms < config.windowing.anchored_gauge_min_landmarks) {
            const utils::VariableId break_var =
                slam::pose_variable_id(trajectory[k_curr].pose_id);
            if (break_var.is_valid() && problem.initial_state.contains(break_var)) {
                problem.graph.emplace_factor<slam::PosePriorFactor>(
                    break_var,
                    problem.initial_state.pose(break_var),
                    soft_prior_cov
                );
                ++problem.prior_factor_count;
            }
        }
    }

    return problem;
}

} // namespace estimator

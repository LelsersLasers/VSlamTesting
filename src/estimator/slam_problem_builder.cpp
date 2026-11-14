#include "estimator/slam_problem_builder.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <Eigen/Core>

#include "geometry/frames.hpp"
#include "slam/factors.hpp"
#include "slam/robust_loss.hpp"
#include "utils/ids.hpp"

namespace estimator {

namespace {

// Per-pose summary of constraining multi-view landmarks (landmarks observed by >= 2 poses in the graph).
struct PoseMultiviewSummary {
    std::unordered_set<utils::LandmarkId> landmark_ids{};
    std::vector<Eigen::Vector2d> local_positions_m{};
};

// Partitioning summary for a landmark's in-graph observations across continuous passes.
struct ObservationPassPartition {
    std::vector<size_t> pass_obs_counts{};
    std::vector<double> pass_min_range_m{};
    size_t num_passes = 1;
    size_t pass1_end_index = 0;
};

// Counts landmarks present in both pose summaries.
[[nodiscard]] size_t count_shared_landmarks(
    const PoseMultiviewSummary& prev_summary,
    const PoseMultiviewSummary& curr_summary
) noexcept {
    size_t shared = 0;
    for (utils::LandmarkId id : curr_summary.landmark_ids) {
        if (prev_summary.landmark_ids.contains(id)) {
            ++shared;
        }
    }
    return shared;
}

// Builds a diagonal $3 \times 3$ fallback relative-pose covariance matrix.
[[nodiscard]] Eigen::Matrix3d build_fallback_relative_covariance(
    const SlamBackendConfig& config
) noexcept {
    const double trans_sigma_m =
        std::max(1.0e-4, utils::siValue(config.fallback_rel_trans_sigma));
    const double yaw_sigma_rad =
        std::max(1.0e-4, utils::siValue(config.fallback_rel_yaw_sigma));

    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    cov(0, 0) = trans_sigma_m * trans_sigma_m;
    cov(1, 1) = trans_sigma_m * trans_sigma_m;
    cov(2, 2) = yaw_sigma_rad * yaw_sigma_rad;
    return cov;
}

// Regularizes a $3 \times 3$ relative pose covariance so it is strictly symmetric positive-definite.
[[nodiscard]] Eigen::Matrix3d sanitize_relative_covariance(
    const Eigen::Matrix3d& raw_cov,
    const SlamBackendConfig& config
) noexcept {
    if (!raw_cov.allFinite() || raw_cov.isZero(1.0e-12)) {
        return build_fallback_relative_covariance(config);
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
    const SlamBackendConfig& config
) noexcept {
    const Eigen::Matrix3d fallback_cov = build_fallback_relative_covariance(config);

    // When registration succeeded using additional unmapped tracks not shared as multi-view landmarks,
    // inflate registration covariance so shared cones' Fisher information is subtracted out.
    if (node.pose_observable &&
        node.inlier_count > shared_multiview_count &&
        !node.relative_covariance.isZero(1.0e-12)) {
        const size_t unmapped_inliers = node.inlier_count - shared_multiview_count;
        const double inflation =
            static_cast<double>(node.inlier_count) /
            static_cast<double>(unmapped_inliers);
        return sanitize_relative_covariance(inflation * node.relative_covariance, config);
    }

    // For coasting/lost frames or degenerate narrow-spread frames where all tracks are already in the graph,
    // use at least the weak motion-continuity fallback covariance so cone information is never double-counted.
    if (!node.relative_covariance.isZero(1.0e-12) && node.relative_covariance.allFinite()) {
        Eigen::Matrix3d cov = sanitize_relative_covariance(node.relative_covariance, config);
        cov(0, 0) = std::max(cov(0, 0), fallback_cov(0, 0));
        cov(1, 1) = std::max(cov(1, 1), fallback_cov(1, 1));
        cov(2, 2) = std::max(cov(2, 2), fallback_cov(2, 2));
        return cov;
    }

    return fallback_cov;
}

// Conditions a vehicle-frame cone measurement covariance using Schur-complement lateral bearing decoupling
// and equicorrelation longitudinal depth inflation $1 + \rho_x (\min(N, N_{\max}) - 1)$.
[[nodiscard]] Eigen::Matrix2d build_cone_factor_covariance(
    const mapping::LocalConeObservation& local_obs,
    size_t observation_count_for_landmark,
    const SlamBackendConfig& config
) noexcept {
    const Eigen::Matrix2d raw_cov = utils::siValue(local_obs.covariance);
    const size_t max_corr = std::max<size_t>(1, config.max_correlated_depth_frames);
    const size_t capped_count =
        std::max<size_t>(1, std::min(observation_count_for_landmark, max_corr));
    const double rho = std::max(0.0, config.depth_correlation_rho);
    const double depth_corr_scale = 1.0 + rho * static_cast<double>(capped_count - 1);
    const double floor_x_m = std::max(0.0, utils::siValue(config.cone_longitudinal_sigma_floor));

    const Eigen::Matrix2d decoupled = geometry::decouple_vehicle_ray_covariance(
        raw_cov,
        utils::length(0.0),
        config.cone_lateral_sigma_floor,
        config.uncorrelated_radial_lateral_weight
    );

    Eigen::Matrix2d cov = Eigen::Matrix2d::Zero();
    cov(0, 0) = std::max(
        1.0e-6,
        depth_corr_scale * raw_cov(0, 0) + floor_x_m * floor_x_m
    );
    cov(1, 1) = decoupled(1, 1);

    if (observation_count_for_landmark > 1) {
        const double gain =
            std::clamp(config.repeated_observation_information_gain, 0.02, 1.0);
        cov(1, 1) /= gain;
    }
    return cov;
}

// Collects unique in-graph pose observations passing `max_cone_factor_variance_m2`,
// falling back to the single lowest-variance observation only if every observation exceeded the gate.
[[nodiscard]] std::vector<const mapping::LandmarkObservationRecord*>
collect_valid_landmark_observations(
    const mapping::GlobalLandmark& lm,
    const std::unordered_map<utils::PoseId, size_t>& pose_idx_by_id,
    const SlamBackendConfig& config
) {
    std::vector<const mapping::LandmarkObservationRecord*> valid_records;
    valid_records.reserve(lm.observation_history.size());
    std::unordered_set<utils::PoseId> seen_poses;
    seen_poses.reserve(lm.observation_history.size());

    const mapping::LandmarkObservationRecord* min_var_fallback = nullptr;
    double min_var_trace = std::numeric_limits<double>::infinity();

    for (const mapping::LandmarkObservationRecord& rec : lm.observation_history) {
        if (!pose_idx_by_id.contains(rec.pose_id) ||
            !seen_poses.insert(rec.pose_id).second) {
            continue;
        }
        const double obs_var_trace =
            utils::siValue(rec.local_observation.covariance).trace();
        if (obs_var_trace < min_var_trace) {
            min_var_trace = obs_var_trace;
            min_var_fallback = &rec;
        }
        if (obs_var_trace <= config.max_cone_factor_variance_m2) {
            valid_records.push_back(&rec);
        }
    }
    if (valid_records.empty() && min_var_fallback != nullptr) {
        valid_records.push_back(min_var_fallback);
    }
    return valid_records;
}

// Partitions `valid_records` into continuous observation passes separated by `>= reobservation_min_frame_gap`
// so equicorrelated depth inflation and excess-range lever-arm damping apply per pass.
[[nodiscard]] ObservationPassPartition partition_observation_passes(
    const std::vector<const mapping::LandmarkObservationRecord*>& valid_records,
    const SlamBackendConfig& config
) {
    ObservationPassPartition part;
    part.pass_obs_counts.assign(valid_records.size(), valid_records.size());
    part.pass_min_range_m.assign(valid_records.size(), 100.0);
    part.num_passes = 0;
    part.pass1_end_index = valid_records.size();

    if (valid_records.empty()) {
        return part;
    }

    size_t pass_start = 0;
    for (size_t i = 1; i <= valid_records.size(); ++i) {
        const bool pass_boundary =
            (i == valid_records.size()) ||
            (config.reobservation_min_frame_gap > 0 &&
             valid_records[i]->frame_index > valid_records[i - 1]->frame_index &&
             (valid_records[i]->frame_index - valid_records[i - 1]->frame_index) >=
                 config.reobservation_min_frame_gap);
        if (pass_boundary) {
            if (part.num_passes == 0) {
                part.pass1_end_index = i;
            }
            const size_t pass_len = i - pass_start;
            double min_r = 100.0;
            for (size_t j = pass_start; j < i; ++j) {
                const double r =
                    utils::siValue(valid_records[j]->local_observation.position).norm();
                if (r < min_r) {
                    min_r = r;
                }
            }
            for (size_t j = pass_start; j < i; ++j) {
                part.pass_obs_counts[j] = pass_len;
                part.pass_min_range_m[j] = min_r;
            }
            pass_start = i;
            ++part.num_passes;
        }
    }
    return part;
}

// Checks whether a later-pass observation's heading is compatible with Pass 1 at matching range.
[[nodiscard]] bool is_reobservation_heading_compatible(
    const std::vector<const mapping::LandmarkObservationRecord*>& valid_records,
    size_t idx,
    size_t pass1_end_index,
    const slam::State& initial_state,
    const SlamBackendConfig& config
) {
    const mapping::LandmarkObservationRecord* rec = valid_records[idx];
    const bool is_later_pass_obs =
        (idx >= pass1_end_index) ||
        (rec->frame_index >=
         valid_records.front()->frame_index + config.min_inter_pass_yaw_gate_frames);
    if (!is_later_pass_obs) {
        return true;
    }

    const double obs_r = utils::siValue(rec->local_observation.position).norm();
    double best_dr = std::numeric_limits<double>::infinity();
    size_t best_j = 0;
    for (size_t j = 0; j < pass1_end_index; ++j) {
        const double r_j =
            utils::siValue(valid_records[j]->local_observation.position).norm();
        const double dr = std::abs(r_j - obs_r);
        if (dr < best_dr) {
            best_dr = dr;
            best_j = j;
        }
    }

    const utils::VariableId ref_pose_var =
        utils::pose_variable_id(valid_records[best_j]->pose_id);
    const utils::VariableId cur_pose_var =
        utils::pose_variable_id(rec->pose_id);
    const double state_ref_yaw = utils::siValue(initial_state.pose(ref_pose_var).yaw);
    const double state_cur_yaw = utils::siValue(initial_state.pose(cur_pose_var).yaw);
    const double state_dyaw =
        std::abs(std::remainder(state_cur_yaw - state_ref_yaw, 2.0 * M_PI));
    double effective_dyaw = state_dyaw;

    const double rec_ref_yaw = utils::siValue(valid_records[best_j]->vehicle_yaw);
    const double rec_cur_yaw = utils::siValue(rec->vehicle_yaw);
    if (std::abs(rec_ref_yaw) > 1.0e-9 || std::abs(rec_cur_yaw) > 1.0e-9) {
        const double rec_dyaw =
            std::abs(std::remainder(rec_cur_yaw - rec_ref_yaw, 2.0 * M_PI));
        effective_dyaw = std::min(state_dyaw, rec_dyaw);
    }

    return effective_dyaw <= utils::siValue(config.max_reobservation_heading_diff);
}

// Adds active 2D landmark variables and ConeObservationFactors to `problem`.
void add_landmark_cone_factors(
    const std::vector<mapping::GlobalLandmark>& landmarks,
    const std::unordered_map<utils::PoseId, size_t>& pose_idx_by_id,
    const SlamBackendConfig& config,
    const slam::State* warm_start_state,
    BuiltSlamProblem& problem,
    std::vector<PoseMultiviewSummary>& multiview_per_pose
) {
    const std::shared_ptr<const slam::RobustLoss> cone_loss =
        (config.huber_cone_threshold > 0.0)
            ? std::make_shared<const slam::HuberLoss>(config.huber_cone_threshold)
            : nullptr;
    const std::shared_ptr<const slam::RobustLoss> multipass_loss =
        (config.huber_cone_threshold > 0.0 && config.multipass_huber_threshold > 0.0)
            ? std::make_shared<const slam::HuberLoss>(config.multipass_huber_threshold)
            : cone_loss;

    const bool use_physical_depth_discount = (config.depth_correlation_rho > 0.0);
    const double excess_margin_m = std::max(0.0, utils::siValue(config.excess_range_margin));

    for (const mapping::GlobalLandmark& lm : landmarks) {
        const utils::VariableId lm_var = utils::landmark_variable_id(lm.id);
        if (!lm.is_active() || !lm_var.is_valid()) {
            continue;
        }

        const std::vector<const mapping::LandmarkObservationRecord*> valid_records =
            collect_valid_landmark_observations(lm, pose_idx_by_id, config);
        if (valid_records.empty()) {
            continue;
        }

        utils::Position2d init_lm_pos = lm.position;
        if (warm_start_state != nullptr && warm_start_state->contains(lm_var)) {
            init_lm_pos = warm_start_state->landmark(lm_var);
        }
        problem.initial_state.set_landmark(lm_var, init_lm_pos);
        ++problem.landmark_variable_count;

        const ObservationPassPartition partition =
            partition_observation_passes(valid_records, config);
        const bool is_multiview = (valid_records.size() >= 2);
        const bool is_multipass = (partition.num_passes >= 2);

        for (size_t idx = 0; idx < valid_records.size(); ++idx) {
            const mapping::LandmarkObservationRecord* rec = valid_records[idx];
            if (!is_reobservation_heading_compatible(
                    valid_records,
                    idx,
                    partition.pass1_end_index,
                    problem.initial_state,
                    config
                )) {
                continue;
            }

            const size_t pose_idx = pose_idx_by_id.at(rec->pose_id);
            const utils::VariableId pose_var = utils::pose_variable_id(rec->pose_id);
            const double obs_r = utils::siValue(rec->local_observation.position).norm();

            Eigen::Matrix2d obs_cov = build_cone_factor_covariance(
                rec->local_observation,
                partition.pass_obs_counts[idx],
                config
            );
            if (use_physical_depth_discount) {
                const double excess_r =
                    std::max(0.0, obs_r - (partition.pass_min_range_m[idx] + excess_margin_m));
                const double span_inflate =
                    1.0 + config.excess_range_weight_quad_scale * excess_r * excess_r;
                const double pass_weight = is_multipass
                    ? (config.multi_pass_depth_discount_weight * span_inflate)
                    : (config.single_pass_depth_discount_weight * span_inflate);
                if (is_multipass) {
                    const double iso_var = 0.5 * (obs_cov(0, 0) + obs_cov(1, 1));
                    obs_cov(0, 0) = pass_weight * iso_var;
                    obs_cov(1, 1) = pass_weight * iso_var;
                } else {
                    obs_cov *= pass_weight;
                }
            }

            problem.graph.emplace_factor<slam::ConeObservationFactor>(
                pose_var,
                lm_var,
                rec->local_observation.position,
                obs_cov,
                (use_physical_depth_discount && is_multipass) ? multipass_loss : cone_loss
            );
            ++problem.cone_factor_count;

            if (is_multiview) {
                multiview_per_pose[pose_idx].landmark_ids.insert(lm.id);
                multiview_per_pose[pose_idx].local_positions_m.push_back(
                    utils::siValue(rec->local_observation.position)
                );
            }
        }
    }
}

// Adds planar circular-arc tangent constraints and variable-dt constant-velocity smoothness priors
// when RelativePoseFactors are disabled.
void add_trajectory_motion_factors(
    const std::vector<odometry::TrajectoryNode>& trajectory,
    const SlamBackendConfig& config,
    BuiltSlamProblem& problem
) {
    if (config.relative_pose_policy != RelativePoseFactorPolicy::Never) {
        return;
    }

    if (utils::siValue(config.planar_arc_lateral_sigma) > 0.0) {
        for (size_t k = 1; k < trajectory.size(); ++k) {
            const utils::VariableId prev_var =
                utils::pose_variable_id(trajectory[k - 1].pose_id);
            const utils::VariableId curr_var =
                utils::pose_variable_id(trajectory[k].pose_id);
            if (!prev_var.is_valid() || !curr_var.is_valid() ||
                !problem.initial_state.contains(prev_var) ||
                !problem.initial_state.contains(curr_var)) {
                continue;
            }
            problem.graph.emplace_factor<slam::PlanarArcMotionFactor>(
                prev_var,
                curr_var,
                config.planar_arc_lateral_sigma
            );
        }
    }

    if (utils::siValue(config.constant_velocity_lon_sigma) > 0.0 &&
        utils::siValue(config.constant_velocity_yaw_sigma) > 0.0) {
        for (size_t k = 2; k < trajectory.size(); ++k) {
            const utils::VariableId p_i = utils::pose_variable_id(trajectory[k - 2].pose_id);
            const utils::VariableId p_j = utils::pose_variable_id(trajectory[k - 1].pose_id);
            const utils::VariableId p_k = utils::pose_variable_id(trajectory[k].pose_id);
            if (!p_i.is_valid() || !p_j.is_valid() || !p_k.is_valid() ||
                !problem.initial_state.contains(p_i) ||
                !problem.initial_state.contains(p_j) ||
                !problem.initial_state.contains(p_k)) {
                continue;
            }

            utils::Duration dt_prev =
                trajectory[k - 1].timestamp - trajectory[k - 2].timestamp;
            utils::Duration dt_curr =
                trajectory[k].timestamp - trajectory[k - 1].timestamp;
            if (utils::siValue(dt_prev) <= 1.0e-6 || utils::siValue(dt_curr) <= 1.0e-6) {
                if (trajectory[k - 1].frame_index <= trajectory[k - 2].frame_index ||
                    trajectory[k].frame_index <= trajectory[k - 1].frame_index) {
                    continue;
                }
                dt_prev = utils::duration(static_cast<double>(
                    trajectory[k - 1].frame_index - trajectory[k - 2].frame_index
                ));
                dt_curr = utils::duration(static_cast<double>(
                    trajectory[k].frame_index - trajectory[k - 1].frame_index
                ));
            }

            problem.graph.emplace_factor<slam::ConstantVelocityMotionFactor>(
                p_i,
                p_j,
                p_k,
                dt_prev,
                dt_curr,
                config.constant_velocity_lon_sigma,
                config.constant_velocity_yaw_sigma
            );
        }
    }
}

// Adds RelativePoseFactors according to the anti-double-counting policy.
void add_relative_pose_factors(
    const std::vector<odometry::TrajectoryNode>& trajectory,
    const std::vector<PoseMultiviewSummary>& multiview_per_pose,
    const SlamBackendConfig& config,
    BuiltSlamProblem& problem
) {
    if (config.relative_pose_policy == RelativePoseFactorPolicy::Never) {
        return;
    }

    const std::shared_ptr<const slam::RobustLoss> rel_loss =
        (config.huber_relative_pose_threshold > 0.0)
            ? std::make_shared<const slam::HuberLoss>(config.huber_relative_pose_threshold)
            : nullptr;
    const bool use_differential_backbone = (config.depth_correlation_rho > 0.0);

    for (size_t k = 1; k < trajectory.size(); ++k) {
        const odometry::TrajectoryNode& prev_node = trajectory[k - 1];
        const odometry::TrajectoryNode& curr_node = trajectory[k];
        const utils::VariableId prev_var = utils::pose_variable_id(prev_node.pose_id);
        const utils::VariableId curr_var = utils::pose_variable_id(curr_node.pose_id);
        if (!prev_var.is_valid() || !curr_var.is_valid() ||
            !problem.initial_state.contains(prev_var) ||
            !problem.initial_state.contains(curr_var)) {
            continue;
        }

        if (use_differential_backbone) {
            Eigen::Matrix3d rel_cov = Eigen::Matrix3d::Zero();
            if (!curr_node.relative_covariance.allFinite() ||
                curr_node.relative_covariance.isZero(1.0e-12)) {
                rel_cov = build_fallback_relative_covariance(config);
            } else {
                rel_cov(0, 0) = std::max(
                    config.differential_backbone_min_trans_var_m2,
                    curr_node.relative_covariance(0, 0)
                );
                rel_cov(1, 1) = std::max(
                    config.differential_backbone_min_trans_var_m2,
                    curr_node.relative_covariance(1, 1)
                );
                rel_cov(2, 2) = std::clamp(
                    curr_node.relative_covariance(2, 2),
                    config.differential_backbone_min_yaw_var_rad2,
                    config.differential_backbone_max_yaw_var_rad2
                );
            }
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

        if (config.relative_pose_policy == RelativePoseFactorPolicy::Always) {
            const Eigen::Matrix3d rel_cov =
                sanitize_relative_covariance(curr_node.relative_covariance, config);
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

        // UnconstrainedPosesOnly: skip RelativePoseFactor when shared multi-view landmarks already
        // constrain pose progression with non-degenerate spatial spread (zero cone double counting).
        const size_t shared_mv = count_shared_landmarks(
            multiview_per_pose[k - 1],
            multiview_per_pose[k]
        );
        const utils::Length mv_spread =
            geometry::compute_rms_point_spread(multiview_per_pose[k].local_positions_m);
        const bool well_constrained_by_cones =
            (shared_mv >= config.min_shared_multiview_landmarks) &&
            (mv_spread >= config.min_multiview_spatial_spread);

        if (well_constrained_by_cones) {
            continue;
        }

        const Eigen::Matrix3d rel_cov = compute_non_double_counted_relative_covariance(
            curr_node,
            shared_mv,
            config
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
    const slam::State* warm_start_state
) {
    BuiltSlamProblem problem;
    if (trajectory.empty()) {
        return problem;
    }

    problem.initial_state.reserve(trajectory.size() + landmarks.size());

    std::unordered_map<utils::PoseId, size_t> pose_idx_by_id;
    pose_idx_by_id.reserve(trajectory.size());

    // 1. Initialize SE(2) pose variables (anchored at Pose 0, warm-started when available).
    for (size_t k = 0; k < trajectory.size(); ++k) {
        const odometry::TrajectoryNode& node = trajectory[k];
        const utils::VariableId pose_var = utils::pose_variable_id(node.pose_id);
        if (!pose_var.is_valid()) {
            continue;
        }
        pose_idx_by_id.emplace(node.pose_id, k);

        geometry::Pose2d init_pose = node.world_from_vehicle;
        if (k > 0 && warm_start_state != nullptr) {
            if (warm_start_state->contains(pose_var)) {
                init_pose = warm_start_state->pose(pose_var);
            } else {
                const utils::VariableId prev_var =
                    utils::pose_variable_id(trajectory[k - 1].pose_id);
                if (prev_var.is_valid() && problem.initial_state.contains(prev_var)) {
                    init_pose = problem.initial_state.pose(prev_var).compose(
                        node.relative_motion
                    );
                }
            }
        }

        problem.initial_state.set_pose(pose_var, init_pose);
        ++problem.pose_variable_count;
    }

    if (problem.pose_variable_count == 0) {
        return problem;
    }

    // 2. Anchor the first valid world pose $T_0$ with a PosePriorFactor to remove global SE(2) gauge freedom.
    const double prior_xy_m =
        std::max(1.0e-7, utils::siValue(config.anchor_prior_trans_sigma));
    const double prior_yaw_rad =
        std::max(1.0e-7, utils::siValue(config.anchor_prior_yaw_sigma));
    Eigen::Matrix3d prior_cov = Eigen::Matrix3d::Zero();
    prior_cov(0, 0) = prior_xy_m * prior_xy_m;
    prior_cov(1, 1) = prior_xy_m * prior_xy_m;
    prior_cov(2, 2) = prior_yaw_rad * prior_yaw_rad;

    for (const odometry::TrajectoryNode& node : trajectory) {
        const utils::VariableId anchor_var = utils::pose_variable_id(node.pose_id);
        if (anchor_var.is_valid() && problem.initial_state.contains(anchor_var)) {
            problem.graph.emplace_factor<slam::PosePriorFactor>(
                anchor_var,
                node.world_from_vehicle,
                prior_cov
            );
            problem.prior_factor_count = 1;
            break;
        }
    }

    // 3. Add active 2D landmark variables and ConeObservationFactors from raw vehicle-frame observations.
    std::vector<PoseMultiviewSummary> multiview_per_pose(trajectory.size());
    add_landmark_cone_factors(
        landmarks,
        pose_idx_by_id,
        config,
        warm_start_state,
        problem,
        multiview_per_pose
    );

    // 4. Add trajectory smoothness factors when RelativePoseFactors are disabled.
    add_trajectory_motion_factors(trajectory, config, problem);

    // 5. Add optional RelativePoseFactors according to the anti-double-counting policy.
    add_relative_pose_factors(trajectory, multiview_per_pose, config, problem);

    return problem;
}

} // namespace estimator

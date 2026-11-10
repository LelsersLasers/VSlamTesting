#include "slam/slam_backend.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <Eigen/Eigenvalues>

#include "slam/factors.hpp"
#include "slam/marginal_covariance.hpp"
#include "slam/robust_loss.hpp"

namespace slam {

namespace {

// Per-pose summary of constraining multi-view landmarks (landmarks observed by >= 2 poses in the graph).
struct PoseMultiviewSummary {
    std::unordered_set<utils::LandmarkId> landmark_ids{};
    std::vector<Eigen::Vector2d> local_positions_m{};
};

// Computes spatial RMS spread of multi-view cone observations in a single pose's vehicle frame.
[[nodiscard]] utils::Length compute_local_rms_spread(
    const std::vector<Eigen::Vector2d>& points_m
) noexcept {
    if (points_m.size() < 2) {
        return utils::length(0.0);
    }

    Eigen::Vector2d centroid = Eigen::Vector2d::Zero();
    for (const Eigen::Vector2d& pt : points_m) {
        centroid += pt;
    }
    centroid /= static_cast<double>(points_m.size());

    double sum_sq = 0.0;
    for (const Eigen::Vector2d& pt : points_m) {
        sum_sq += (pt - centroid).squaredNorm();
    }
    return utils::length(std::sqrt(sum_sq / static_cast<double>(points_m.size())));
}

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

// Conditions a vehicle-frame cone measurement covariance using Schur-complement lateral decoupling
// (stripping shared chassis-pitch radial correlation from camera bearing) and correlation discounting.
[[nodiscard]] Eigen::Matrix2d build_cone_factor_covariance(
    const mapping::LocalConeObservation& local_obs,
    size_t observation_count_for_landmark,
    const SlamBackendConfig& config
) noexcept {
    const Eigen::Matrix2d raw_cov = utils::siValue(local_obs.covariance);
    Eigen::Matrix2d conditioned = Eigen::Matrix2d::Zero();

    if (config.decouple_cone_ray_covariance) {
        const double floor_x_m = utils::siValue(config.cone_longitudinal_sigma_floor);
        const double floor_y_m = utils::siValue(config.cone_lateral_sigma_floor);
        const double var_x_raw = std::max(1.0e-9, raw_cov(0, 0));
        const double cond_var_y = std::max(
            1.0e-6,
            raw_cov(1, 1) - (raw_cov(0, 1) * raw_cov(1, 0)) / var_x_raw
        );
        const double radial_var_y = std::max(0.0, raw_cov(1, 1) - cond_var_y);
        const double radial_weight = std::max(0.0, config.uncorrelated_radial_lateral_weight);
        const double depth_corr_scale = static_cast<double>(std::max<size_t>(
            1,
            std::min(observation_count_for_landmark, config.max_correlated_depth_frames)
        ));

        conditioned(0, 0) = std::max(
            1.0e-6,
            depth_corr_scale * raw_cov(0, 0) + floor_x_m * floor_x_m
        );
        conditioned(1, 1) = std::max(
            1.0e-6,
            cond_var_y + radial_weight * radial_var_y + floor_y_m * floor_y_m
        );
        if (observation_count_for_landmark > 1) {
            const double gain =
                std::clamp(config.repeated_observation_information_gain, 0.02, 1.0);
            conditioned(1, 1) /= gain;
        }
        return conditioned;
    } else {
        const double base_floor_m = utils::siValue(config.cone_base_sigma_floor);
        Eigen::Matrix2d cov_m2 = raw_cov;
        cov_m2.diagonal().array() += base_floor_m * base_floor_m;
        conditioned = mapping::condition_cone_covariance_2d(
            cov_m2,
            config.min_landmark_positional_sigma,
            config.cross_ray_variance_fraction
        );
    }

    if (observation_count_for_landmark > 1) {
        const double gain =
            std::clamp(config.repeated_observation_information_gain, 0.02, 1.0);
        conditioned /= gain;
    }
    return conditioned;
}

// Enforces minimum positional variance $\sigma_{\min}^2$ on an optimized 2D landmark marginal covariance block.
[[nodiscard]] Eigen::Matrix2d enforce_landmark_marginal_floor(
    const Eigen::Matrix2d& cov_m2,
    utils::Length min_sigma
) noexcept {
    const double min_s = utils::siValue(min_sigma);
    if (min_s <= 0.0) {
        return cov_m2;
    }
    const double min_var = min_s * min_s;
    const Eigen::Matrix2d sym = 0.5 * (cov_m2 + cov_m2.transpose());
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> solver(sym);
    if (solver.info() != Eigen::Success) {
        return sym;
    }
    Eigen::Vector2d evals = solver.eigenvalues().cwiseMax(min_var);
    const Eigen::Matrix2d& evecs = solver.eigenvectors();
    return (evecs * evals.asDiagonal() * evecs.transpose()).eval();
}

} // namespace

BuiltSlamProblem build_slam_problem(
    const std::vector<odometry::TrajectoryNode>& trajectory,
    const std::vector<mapping::GlobalLandmark>& landmarks,
    const SlamBackendConfig& config,
    const State* warm_start_state
) {
    BuiltSlamProblem problem;
    if (trajectory.empty()) {
        return problem;
    }

    std::unordered_map<utils::PoseId, size_t> pose_idx_by_id;
    pose_idx_by_id.reserve(trajectory.size());

    // 1. Initialize SE(2) pose variables (anchored at Pose 0, warm-started when available).
    for (size_t k = 0; k < trajectory.size(); ++k) {
        const odometry::TrajectoryNode& node = trajectory[k];
        if (!node.pose_id.is_valid()) {
            continue;
        }
        const utils::VariableId pose_var = pose_variable_id(node.pose_id);
        pose_idx_by_id.emplace(node.pose_id, k);

        geometry::Pose2d init_pose = node.world_from_vehicle;
        if (k > 0 && warm_start_state != nullptr) {
            if (warm_start_state->contains(pose_var)) {
                init_pose = warm_start_state->pose(pose_var);
            } else {
                const utils::VariableId prev_var =
                    pose_variable_id(trajectory[k - 1].pose_id);
                if (problem.initial_state.contains(prev_var)) {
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

    // 2. Anchor the initial world pose $T_0$ with a PosePriorFactor to remove global SE(2) gauge freedom.
    const double prior_xy_m =
        std::max(1.0e-7, utils::siValue(config.anchor_prior_trans_sigma));
    const double prior_yaw_rad =
        std::max(1.0e-7, utils::siValue(config.anchor_prior_yaw_sigma));
    Eigen::Matrix3d prior_cov = Eigen::Matrix3d::Zero();
    prior_cov(0, 0) = prior_xy_m * prior_xy_m;
    prior_cov(1, 1) = prior_xy_m * prior_xy_m;
    prior_cov(2, 2) = prior_yaw_rad * prior_yaw_rad;

    problem.graph.emplace_factor<PosePriorFactor>(
        pose_variable_id(trajectory.front().pose_id),
        trajectory.front().world_from_vehicle,
        prior_cov
    );
    problem.prior_factor_count = 1;

    // 3. Add active 2D landmark variables and ConeObservationFactors from raw vehicle-frame observations.
    const std::shared_ptr<const RobustLoss> cone_loss =
        (config.huber_cone_threshold > 0.0)
            ? std::make_shared<const HuberLoss>(config.huber_cone_threshold)
            : nullptr;

    std::vector<PoseMultiviewSummary> multiview_per_pose(trajectory.size());

    for (const mapping::GlobalLandmark& lm : landmarks) {
        if (!lm.is_active() || !lm.id.is_valid()) {
            continue;
        }

        // Collect unique in-graph pose observations for this landmark.
        std::vector<const mapping::LandmarkObservationRecord*> valid_records;
        valid_records.reserve(lm.observation_history.size());
        std::unordered_set<utils::PoseId> seen_poses;
        seen_poses.reserve(lm.observation_history.size());

        for (const mapping::LandmarkObservationRecord& rec : lm.observation_history) {
            const double obs_var_trace =
                utils::siValue(rec.local_observation.covariance).trace();
            if (obs_var_trace > config.max_cone_factor_variance_m2 &&
                !valid_records.empty()) {
                continue;
            }
            if (pose_idx_by_id.contains(rec.pose_id) &&
                seen_poses.insert(rec.pose_id).second) {
                valid_records.push_back(&rec);
            }
        }
        if (valid_records.empty()) {
            continue;
        }

        const utils::VariableId lm_var = landmark_variable_id(lm.id);
        utils::Position2d init_lm_pos = lm.position;
        if (warm_start_state != nullptr && warm_start_state->contains(lm_var)) {
            init_lm_pos = warm_start_state->landmark(lm_var);
        }
        problem.initial_state.set_landmark(lm_var, init_lm_pos);
        ++problem.landmark_variable_count;

        const bool is_multiview = (valid_records.size() >= 2);
        for (const mapping::LandmarkObservationRecord* rec : valid_records) {
            const utils::VariableId pose_var = pose_variable_id(rec->pose_id);
            const Eigen::Matrix2d obs_cov = build_cone_factor_covariance(
                rec->local_observation,
                valid_records.size(),
                config
            );

            problem.graph.emplace_factor<ConeObservationFactor>(
                pose_var,
                lm_var,
                rec->local_observation.position,
                obs_cov,
                cone_loss
            );
            ++problem.cone_factor_count;

            if (is_multiview) {
                const size_t pose_idx = pose_idx_by_id.at(rec->pose_id);
                multiview_per_pose[pose_idx].landmark_ids.insert(lm.id);
                multiview_per_pose[pose_idx].local_positions_m.push_back(
                    utils::siValue(rec->local_observation.position)
                );
            }
        }
    }

    // 4. Add planar circular-arc tangent constraints and constant-velocity second-difference smoothness priors
    // between consecutive poses (pure kinematic trajectory regularity; zero cone double-counting).
    if (utils::siValue(config.planar_arc_lateral_sigma) > 0.0) {
        for (size_t k = 1; k < trajectory.size(); ++k) {
            const utils::VariableId prev_var = pose_variable_id(trajectory[k - 1].pose_id);
            const utils::VariableId curr_var = pose_variable_id(trajectory[k].pose_id);
            if (!problem.initial_state.contains(prev_var) ||
                !problem.initial_state.contains(curr_var)) {
                continue;
            }
            problem.graph.emplace_factor<PlanarArcMotionFactor>(
                prev_var,
                curr_var,
                config.planar_arc_lateral_sigma
            );
        }
    }

    if (utils::siValue(config.constant_velocity_lon_sigma) > 0.0 &&
        utils::siValue(config.constant_velocity_yaw_sigma) > 0.0) {
        for (size_t k = 2; k < trajectory.size(); ++k) {
            const uint64_t gap_prev =
                trajectory[k - 1].frame_index - trajectory[k - 2].frame_index;
            const uint64_t gap_curr =
                trajectory[k].frame_index - trajectory[k - 1].frame_index;
            if (gap_prev == 0 || gap_prev != gap_curr) {
                continue;
            }

            const utils::VariableId p_i = pose_variable_id(trajectory[k - 2].pose_id);
            const utils::VariableId p_j = pose_variable_id(trajectory[k - 1].pose_id);
            const utils::VariableId p_k = pose_variable_id(trajectory[k].pose_id);
            if (!problem.initial_state.contains(p_i) ||
                !problem.initial_state.contains(p_j) ||
                !problem.initial_state.contains(p_k)) {
                continue;
            }

            problem.graph.emplace_factor<ConstantVelocityMotionFactor>(
                p_i,
                p_j,
                p_k,
                config.constant_velocity_lon_sigma,
                config.constant_velocity_yaw_sigma
            );
        }
    }

    // 5. Add optional RelativePoseFactors according to the anti-double-counting policy.
    if (config.relative_pose_policy != RelativePoseFactorPolicy::Never) {
        const std::shared_ptr<const RobustLoss> rel_loss =
            (config.huber_relative_pose_threshold > 0.0)
                ? std::make_shared<const HuberLoss>(config.huber_relative_pose_threshold)
                : nullptr;

        for (size_t k = 1; k < trajectory.size(); ++k) {
            const odometry::TrajectoryNode& prev_node = trajectory[k - 1];
            const odometry::TrajectoryNode& curr_node = trajectory[k];
            const utils::VariableId prev_var = pose_variable_id(prev_node.pose_id);
            const utils::VariableId curr_var = pose_variable_id(curr_node.pose_id);
            if (!problem.initial_state.contains(prev_var) ||
                !problem.initial_state.contains(curr_var)) {
                continue;
            }

            if (config.relative_pose_policy == RelativePoseFactorPolicy::Always) {
                const Eigen::Matrix3d rel_cov =
                    sanitize_relative_covariance(curr_node.relative_covariance, config);
                problem.graph.emplace_factor<RelativePoseFactor>(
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
                compute_local_rms_spread(multiview_per_pose[k].local_positions_m);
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
            problem.graph.emplace_factor<RelativePoseFactor>(
                prev_var,
                curr_var,
                curr_node.relative_motion,
                rel_cov,
                rel_loss
            );
            ++problem.relative_pose_factor_count;
        }
    }

    return problem;
}

SlamBackend::SlamBackend(const SlamBackendConfig& config)
    : config_(config) {}

void SlamBackend::reset() noexcept {
    this->warm_start_state_.clear();
    this->latest_result_ = SlamBackendResult{};
}

geometry::Pose2d SlamBackend::predict_world_pose(
    const odometry::OdometryResult& odometry_result
) const noexcept {
    if (this->latest_result_.optimized_trajectory.empty() ||
        odometry_result.frame_index <= 1 ||
        !odometry_result.latest_node.has_value()) {
        return odometry_result.current_pose;
    }

    return this->latest_result_.current_pose.compose(
        odometry_result.latest_node->relative_motion
    );
}

odometry::OdometryResult SlamBackend::predict_odometry(
    const odometry::OdometryResult& raw_odometry
) const noexcept {
    if (this->latest_result_.optimized_trajectory.empty() ||
        raw_odometry.frame_index <= 1 ||
        !raw_odometry.latest_node.has_value()) {
        return raw_odometry;
    }

    odometry::OdometryResult predicted = raw_odometry;
    const odometry::TrajectoryNode& step = *raw_odometry.latest_node;
    predicted.current_pose =
        this->latest_result_.current_pose.compose(step.relative_motion);
    predicted.current_pose_covariance = geometry::propagate_pose_covariance(
        this->latest_result_.current_pose,
        this->latest_result_.current_pose_covariance,
        step.relative_motion,
        step.relative_covariance
    );
    return predicted;
}

SlamBackendResult SlamBackend::update(
    const std::vector<odometry::TrajectoryNode>& trajectory,
    const std::vector<mapping::GlobalLandmark>& landmarks
) {
    if (trajectory.empty()) {
        this->reset();
        return this->latest_result_;
    }

    const uint64_t latest_frame = trajectory.back().frame_index;
    const uint64_t cadence = std::max<uint64_t>(1, this->config_.optimize_every_n_frames);
    bool reobserved_long_term_landmark = false;
    for (const mapping::GlobalLandmark& lm : landmarks) {
        if (lm.is_active() &&
            lm.last_observed_frame == latest_frame &&
            latest_frame > lm.created_frame + 90) {
            reobserved_long_term_landmark = true;
            break;
        }
    }
    const bool should_optimize =
        this->latest_result_.optimized_trajectory.empty() ||
        trajectory.size() <= 2 ||
        reobserved_long_term_landmark ||
        (latest_frame % cadence == 0);

    if (!should_optimize &&
        this->latest_result_.optimized_trajectory.size() + 1 == trajectory.size()) {
        // Propagate the newest odometry step smoothly onto the latest optimized trajectory between graph solves.
        odometry::TrajectoryNode appended = trajectory.back();
        const odometry::TrajectoryNode& prev_opt =
            this->latest_result_.optimized_trajectory.back();
        appended.world_from_vehicle =
            prev_opt.world_from_vehicle.compose(appended.relative_motion);
        appended.pose_covariance = geometry::propagate_pose_covariance(
            prev_opt.world_from_vehicle,
            prev_opt.pose_covariance,
            appended.relative_motion,
            appended.relative_covariance
        );

        this->warm_start_state_.set_pose(
            pose_variable_id(appended.pose_id),
            appended.world_from_vehicle
        );
        this->latest_result_.optimized_trajectory.push_back(appended);
        this->latest_result_.current_pose = appended.world_from_vehicle;
        this->latest_result_.current_pose_covariance = appended.pose_covariance;
        this->latest_result_.trajectory_min = utils::vector2(
            std::min(utils::x(this->latest_result_.trajectory_min), appended.world_from_vehicle.x()),
            std::min(utils::y(this->latest_result_.trajectory_min), appended.world_from_vehicle.y())
        );
        this->latest_result_.trajectory_max = utils::vector2(
            std::max(utils::x(this->latest_result_.trajectory_max), appended.world_from_vehicle.x()),
            std::max(utils::y(this->latest_result_.trajectory_max), appended.world_from_vehicle.y())
        );
        // Refresh optimized_landmarks from the current GlobalConeMap state (which already incorporates the last
        // synced graph solve plus incremental observations) so callers always see up-to-date landmark estimates.
        this->latest_result_.optimized_landmarks.clear();
        this->latest_result_.optimized_landmarks.reserve(landmarks.size());
        for (const mapping::GlobalLandmark& lm : landmarks) {
            if (lm.is_active() && lm.id.is_valid()) {
                this->latest_result_.optimized_landmarks.push_back(
                    mapping::OptimizedLandmarkEstimate{
                        .id = lm.id,
                        .position = lm.position,
                        .marginal_covariance = lm.marginal_covariance
                    }
                );
            }
        }
        this->latest_result_.diagnostics.optimized_this_frame = false;
        return this->latest_result_;
    }

    BuiltSlamProblem problem = build_slam_problem(
        trajectory,
        landmarks,
        this->config_,
        this->warm_start_state_.empty() ? nullptr : &this->warm_start_state_
    );

    State solved_state = std::move(problem.initial_state);
    const OptimizationSummary opt_summary =
        optimize(problem.graph, solved_state, this->config_.optimizer);

    std::vector<utils::VariableId> marginal_targets;
    marginal_targets.reserve(problem.landmark_variable_count + 1);
    marginal_targets.push_back(pose_variable_id(trajectory.back().pose_id));
    for (const mapping::GlobalLandmark& lm : landmarks) {
        if (lm.is_active() && lm.id.is_valid()) {
            const utils::VariableId lm_var = landmark_variable_id(lm.id);
            if (solved_state.contains(lm_var)) {
                marginal_targets.push_back(lm_var);
            }
        }
    }

    const std::optional<MarginalCovariances> marginals = compute_marginal_covariances(
        problem.graph,
        solved_state,
        this->config_.marginal_diagonal_reg,
        marginal_targets
    );

    if (opt_summary.succeeded()) {
        this->warm_start_state_ = solved_state;
    }

    SlamBackendResult result;
    result.optimized_trajectory.reserve(trajectory.size());
    utils::Position2d min_pos = trajectory.front().world_from_vehicle.translation;
    utils::Position2d max_pos = min_pos;

    for (size_t k = 0; k < trajectory.size(); ++k) {
        odometry::TrajectoryNode opt_node = trajectory[k];
        const utils::VariableId pose_var = pose_variable_id(opt_node.pose_id);
        if (solved_state.contains(pose_var)) {
            opt_node.world_from_vehicle = solved_state.pose(pose_var);
        }
        if (k == 0) {
            opt_node.pose_covariance = Eigen::Matrix3d::Zero();
        } else if (marginals.has_value()) {
            if (const std::optional<Eigen::Matrix3d> p_cov =
                    marginals->pose_covariance(pose_var)) {
                opt_node.pose_covariance = *p_cov;
            } else if (k < this->latest_result_.optimized_trajectory.size() &&
                       this->latest_result_.optimized_trajectory[k].pose_id == opt_node.pose_id) {
                opt_node.pose_covariance =
                    this->latest_result_.optimized_trajectory[k].pose_covariance;
            }
        }

        if (k == 0) {
            min_pos = opt_node.world_from_vehicle.translation;
            max_pos = opt_node.world_from_vehicle.translation;
        } else {
            min_pos = utils::vector2(
                std::min(utils::x(min_pos), opt_node.world_from_vehicle.x()),
                std::min(utils::y(min_pos), opt_node.world_from_vehicle.y())
            );
            max_pos = utils::vector2(
                std::max(utils::x(max_pos), opt_node.world_from_vehicle.x()),
                std::max(utils::y(max_pos), opt_node.world_from_vehicle.y())
            );
        }

        result.optimized_trajectory.push_back(std::move(opt_node));
    }

    result.current_pose = result.optimized_trajectory.back().world_from_vehicle;
    result.current_pose_covariance = result.optimized_trajectory.back().pose_covariance;
    result.trajectory_min = min_pos;
    result.trajectory_max = max_pos;

    result.optimized_landmarks.reserve(problem.landmark_variable_count);
    for (const mapping::GlobalLandmark& lm : landmarks) {
        if (!lm.is_active() || !lm.id.is_valid()) {
            continue;
        }
        const utils::VariableId lm_var = landmark_variable_id(lm.id);
        if (!solved_state.contains(lm_var)) {
            continue;
        }

        Eigen::Matrix2d lm_cov_m2 = utils::siValue(lm.marginal_covariance);
        if (marginals.has_value()) {
            if (const std::optional<Eigen::Matrix2d> m_cov =
                    marginals->landmark_covariance(lm_var)) {
                lm_cov_m2 = enforce_landmark_marginal_floor(
                    *m_cov,
                    this->config_.min_landmark_positional_sigma
                );
            }
        }

        result.optimized_landmarks.push_back(mapping::OptimizedLandmarkEstimate{
            .id = lm.id,
            .position = solved_state.landmark(lm_var),
            .marginal_covariance = utils::cov2d(lm_cov_m2)
        });
    }

    result.diagnostics = SlamOptimizationDiagnostics{
        .optimized_this_frame = true,
        .status = opt_summary.status,
        .pose_variables = problem.pose_variable_count,
        .landmark_variables = problem.landmark_variable_count,
        .cone_factors = problem.cone_factor_count,
        .relative_pose_factors = problem.relative_pose_factor_count,
        .iterations = opt_summary.iterations,
        .initial_cost = opt_summary.initial_cost,
        .final_cost = opt_summary.final_cost
    };

    this->latest_result_ = result;
    return result;
}

} // namespace slam

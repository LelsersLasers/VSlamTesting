#include "estimator/slam_backend.hpp"

#include <algorithm>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "estimator/kinematic_synchronizer.hpp"
#include "slam/marginal_covariance.hpp"
#include "slam/variable_ids.hpp"
#include "utils/ids.hpp"

namespace estimator {

namespace {

// Detects whether any active landmark observed in `latest_frame` bridges an inter-pass gap.
[[nodiscard]] bool has_long_term_landmark_reobservation(
    const std::vector<mapping::GlobalLandmark>& landmarks,
    uint64_t latest_frame,
    uint64_t min_frame_gap
) noexcept {
    for (const mapping::GlobalLandmark& lm : landmarks) {
        if (!lm.is_active() ||
            lm.last_observed_frame != latest_frame ||
            lm.observation_history.size() < 2) {
            continue;
        }
        const size_t n = lm.observation_history.size();
        const uint64_t prev_obs_frame = lm.observation_history[n - 2].frame_index;
        const uint64_t curr_obs_frame = lm.observation_history[n - 1].frame_index;
        if (curr_obs_frame > prev_obs_frame + min_frame_gap) {
            return true;
        }
    }
    return false;
}

} // namespace

SlamBackend::SlamBackend(const SlamBackendConfig& config)
    : config_(config) {}

void SlamBackend::reset() noexcept {
    this->warm_start_state_.clear();
    this->latest_result_ = SlamBackendResult{};
    this->relocalization_.reset();
    this->closure_tracker_.reset();
    this->last_closure_opt_frame_ = 0;
}

odometry::OdometryResult SlamBackend::predict_odometry(
    const odometry::OdometryResult& raw_odometry
) const noexcept {
    if (this->latest_result_.optimized_trajectory.empty() ||
        raw_odometry.frame_index.value <= 1 ||
        !raw_odometry.latest_node.has_value() ||
        this->latest_result_.optimized_trajectory.back().frame_index >=
            raw_odometry.frame_index) {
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
    if (predicted.latest_node.has_value()) {
        predicted.latest_node->world_from_vehicle = predicted.current_pose;
        predicted.latest_node->pose_covariance = predicted.current_pose_covariance;
    }
    return predicted;
}

SlamBackendResult SlamBackend::update(
    const std::vector<odometry::TrajectoryNode>& trajectory,
    const std::vector<mapping::GlobalLandmark>& landmarks,
    const loop_closure::LoopClosureResult& loop_closure
) {
    if (trajectory.empty()) {
        this->reset();
        return this->latest_result_;
    }

    // Bypass factor-graph optimization while relocalizing from post-lap tracking loss: keep the
    // last valid pose/map untouched and append the unobservable node so indices stay 1-to-1 aligned.
    if (trajectory.back().odometry_chain_broken &&
        trajectory.back().estimator_state == odometry::EstimatorState::Lost &&
        !this->latest_result_.optimized_trajectory.empty() &&
        this->latest_result_.optimized_trajectory.size() + 1 == trajectory.size()) {
        odometry::TrajectoryNode lost_node = trajectory.back();
        lost_node.world_from_vehicle = this->latest_result_.current_pose;
        lost_node.pose_observable = false;
        lost_node.odometry_chain_broken = true;
        this->latest_result_.optimized_trajectory.push_back(lost_node);
        this->latest_result_.optimized_landmarks.clear();
        this->latest_result_.diagnostics.optimized_this_frame = false;
        this->latest_result_.diagnostics.total_trajectory_poses =
            this->latest_result_.optimized_trajectory.size();
        return this->latest_result_;
    }

    // Retire any newly Rejected landmarks from backend warm-start and post-lap anchor state.
    for (const mapping::GlobalLandmark& lm : landmarks) {
        if (lm.is_active()) {
            continue;
        }
        const utils::VariableId lm_var = slam::landmark_variable_id(lm.id);
        if (lm_var.is_valid()) {
            (void)this->warm_start_state_.erase(lm_var);
            this->relocalization_.erase_landmark(lm_var);
        }
    }

    const uint64_t latest_frame = trajectory.back().frame_index.value;
    const uint64_t cadence = std::max<uint64_t>(1, this->config_.cadence.optimize_every_n_frames);
    const bool reobserved_long_term_landmark = has_long_term_landmark_reobservation(
        landmarks,
        latest_frame,
        this->config_.cadence.reobservation_min_frame_gap
    );
    const bool cooldown_elapsed =
        (this->last_closure_opt_frame_ == 0) ||
        (latest_frame >=
         this->last_closure_opt_frame_ + this->config_.cadence.closure_reopt_cooldown_frames);

    // Distinguish pre-lap global loop-closure events (full-graph reoptimization to close Lap 1)
    // from post-lap relocalization events (stay in anchored sliding-window mode so multi-lap
    // raw odometry drift can never un-anchor or warp the converged Pass-1 map).
    const bool full_lap_optimized = this->relocalization_.is_full_lap_closure_optimized();
    const bool is_post_lap_relocalization =
        full_lap_optimized &&
        loop_closure.closure_triggered_this_frame &&
        (loop_closure.status == loop_closure::LoopClosureStatus::Verified);
    const bool is_pre_lap_closure_event =
        !full_lap_optimized &&
        (loop_closure.closure_triggered_this_frame ||
         (reobserved_long_term_landmark &&
          loop_closure.status != loop_closure::LoopClosureStatus::TrackingClosedLoop &&
          cooldown_elapsed));
    const bool is_discrete_closure_event =
        is_pre_lap_closure_event || is_post_lap_relocalization;
    const bool has_closure_activity =
        is_pre_lap_closure_event ||
        reobserved_long_term_landmark ||
        loop_closure.is_verified();

    this->closure_tracker_.update_baseline(
        has_closure_activity,
        full_lap_optimized,
        loop_closure,
        cooldown_elapsed,
        latest_frame,
        trajectory,
        this->latest_result_.optimized_trajectory,
        landmarks,
        this->warm_start_state_
    );

    const bool should_optimize =
        this->latest_result_.optimized_trajectory.empty() ||
        trajectory.size() <= 2 ||
        is_discrete_closure_event ||
        loop_closure.relocalized_from_tracking_loss ||
        (latest_frame % cadence == 0);

    if (!should_optimize &&
        this->latest_result_.optimized_trajectory.size() + 1 == trajectory.size()) {
        // Propagate the newest odometry step smoothly onto the latest optimized trajectory between graph solves.
        odometry::TrajectoryNode appended = trajectory.back();
        if (loop_closure.is_verified() &&
            !full_lap_optimized &&
            loop_closure.aligned_odometry.frame_index == appended.frame_index) {
            appended.world_from_vehicle = loop_closure.aligned_odometry.current_pose;
            appended.pose_covariance = loop_closure.aligned_odometry.current_pose_covariance;
        } else {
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
        }

        const utils::VariableId appended_var = slam::pose_variable_id(appended.pose_id);
        if (appended_var.is_valid()) {
            this->warm_start_state_.set_pose(appended_var, appended.world_from_vehicle);
        }
        this->latest_result_.optimized_trajectory.push_back(appended);
        this->latest_result_.optimized_landmarks.clear();
        this->latest_result_.current_pose = appended.world_from_vehicle;
        this->latest_result_.current_pose_covariance = appended.pose_covariance;
        this->closure_tracker_.append_propagated_pose(appended.world_from_vehicle);
        this->latest_result_.closure_correction = this->closure_tracker_.snapshot();
        this->latest_result_.diagnostics.optimized_this_frame = false;
        this->latest_result_.diagnostics.total_trajectory_poses =
            this->latest_result_.optimized_trajectory.size();
        this->relocalization_.record_verified_pose(
            trajectory.size(),
            loop_closure,
            this->config_.relocalization
        );
        return this->latest_result_;
    }

    const MappingPhase phase = this->relocalization_.mapping_phase(this->warm_start_state_);
    const bool closed_loop_anchored = (phase == MappingPhase::ClosedLoopAnchored);

    const std::optional<size_t> bridged_reloc_gap_start =
        this->relocalization_.apply_aligned_pose_and_detect_gap(
            trajectory,
            loop_closure,
            is_post_lap_relocalization,
            this->latest_result_.current_pose,
            !this->latest_result_.optimized_trajectory.empty(),
            this->warm_start_state_,
            this->config_.relocalization
        );

    const SlamBuildContext build_context{
        .phase = phase,
        .min_active_pose_index =
            closed_loop_anchored ? this->relocalization_.min_active_pose_index() : 0,
        .warm_start_state =
            this->warm_start_state_.empty() ? nullptr : &this->warm_start_state_,
        .anchored_landmark_positions =
            this->relocalization_.anchored_landmarks().empty()
                ? nullptr
                : &this->relocalization_.anchored_landmarks()
    };

    BuiltSlamProblem problem = build_slam_problem(
        trajectory,
        landmarks,
        this->config_,
        build_context
    );

    slam::OptimizerConfig solver_config = this->config_.optimizer;
    if (is_discrete_closure_event || loop_closure.relocalized_from_tracking_loss) {
        if (is_discrete_closure_event) {
            this->last_closure_opt_frame_ = latest_frame;
        }
        if (!closed_loop_anchored || is_post_lap_relocalization ||
            loop_closure.relocalized_from_tracking_loss) {
            solver_config.max_iterations = std::max(
                solver_config.max_iterations,
                this->config_.cadence.loop_closure_max_iterations
            );
        }
    }

    slam::State solved_state = std::move(problem.initial_state);
    slam::LinearizedSystem final_sys;
    const slam::OptimizationSummary opt_summary = slam::optimize(
        problem.graph,
        solved_state,
        solver_config,
        &final_sys
    );

    std::vector<utils::VariableId> marginal_targets;
    marginal_targets.reserve(problem.landmark_variable_count + 1);
    const utils::VariableId tail_pose_var =
        slam::pose_variable_id(trajectory.back().pose_id);
    if (tail_pose_var.is_valid() && solved_state.contains(tail_pose_var)) {
        marginal_targets.push_back(tail_pose_var);
    }
    for (const mapping::GlobalLandmark& lm : landmarks) {
        const utils::VariableId lm_var = slam::landmark_variable_id(lm.id);
        if (lm.is_active() && lm_var.is_valid() && solved_state.contains(lm_var)) {
            marginal_targets.push_back(lm_var);
        }
    }

    const std::optional<slam::MarginalCovariances> marginals =
        slam::compute_marginal_covariances(
            std::move(final_sys),
            this->config_.marginal_diagonal_reg,
            marginal_targets
        );

    SlamBackendResult result;
    result.optimized_trajectory.resize(trajectory.size());
    std::vector<size_t> active_indices;
    active_indices.reserve(trajectory.size());
    size_t first_modified_index = trajectory.size();

    for (size_t k = 0; k < trajectory.size(); ++k) {
        const utils::VariableId pose_var = slam::pose_variable_id(trajectory[k].pose_id);
        const bool in_solved_state = pose_var.is_valid() && solved_state.contains(pose_var);
        const bool matches_cached_history =
            closed_loop_anchored &&
            !in_solved_state &&
            k < this->latest_result_.optimized_trajectory.size() &&
            this->latest_result_.optimized_trajectory[k].pose_id == trajectory[k].pose_id;

        if (matches_cached_history) {
            result.optimized_trajectory[k] = this->latest_result_.optimized_trajectory[k];
            active_indices.push_back(k);
            continue;
        }

        first_modified_index = std::min(first_modified_index, k);
        odometry::TrajectoryNode opt_node = trajectory[k];
        if (in_solved_state) {
            opt_node.world_from_vehicle = solved_state.pose(pose_var);
            active_indices.push_back(k);
        } else if (closed_loop_anchored &&
                   pose_var.is_valid() &&
                   this->warm_start_state_.contains(pose_var)) {
            opt_node.world_from_vehicle = this->warm_start_state_.pose(pose_var);
            active_indices.push_back(k);
        }
        if (k == 0) {
            opt_node.pose_covariance = geometry::WorldPoseCovariance3d::zero();
        } else if (marginals.has_value()) {
            if (const std::optional<Eigen::Matrix3d> p_cov =
                    marginals->pose_covariance(pose_var)) {
                opt_node.pose_covariance = geometry::WorldPoseCovariance3d{*p_cov};
            } else if (k < this->latest_result_.optimized_trajectory.size() &&
                       this->latest_result_.optimized_trajectory[k].pose_id == opt_node.pose_id) {
                opt_node.pose_covariance =
                    this->latest_result_.optimized_trajectory[k].pose_covariance;
            }
        }
        result.optimized_trajectory[k] = std::move(opt_node);
    }

    // Smoothly interpolate any intermediate historical poses between strided active keyframes on SE(2),
    // as well as any unlocalized open-loop dropout gap bridged by a post-lap relocalization event.
    for (size_t m = 1; m < active_indices.size(); ++m) {
        if (active_indices[m] > active_indices[m - 1] + 1) {
            first_modified_index = std::min(first_modified_index, active_indices[m - 1] + 1);
            interpolate_se2_trajectory_span(
                result.optimized_trajectory,
                trajectory,
                active_indices[m - 1],
                active_indices[m]
            );
        }
    }
    if (bridged_reloc_gap_start.has_value()) {
        first_modified_index = std::min(first_modified_index, *bridged_reloc_gap_start + 1);
        interpolate_se2_trajectory_span(
            result.optimized_trajectory,
            trajectory,
            *bridged_reloc_gap_start,
            trajectory.size() - 1
        );
    }

    synchronize_optimized_trajectory_kinematics(
        result.optimized_trajectory,
        trajectory,
        this->config_.kinematic_sync,
        closed_loop_anchored ? first_modified_index : 1
    );

    result.current_pose = result.optimized_trajectory.back().world_from_vehicle;
    result.current_pose_covariance = result.optimized_trajectory.back().pose_covariance;

    result.optimized_landmarks.reserve(landmarks.size());
    for (const mapping::GlobalLandmark& lm : landmarks) {
        const utils::VariableId lm_var = slam::landmark_variable_id(lm.id);
        if (!lm.is_active() || !lm_var.is_valid()) {
            continue;
        }
        utils::Position2d lm_pos = lm.position;
        if (solved_state.contains(lm_var)) {
            lm_pos = solved_state.landmark(lm_var);
        } else if (this->warm_start_state_.contains(lm_var)) {
            lm_pos = this->warm_start_state_.landmark(lm_var);
        } else {
            continue;
        }

        Eigen::Matrix2d lm_cov_m2 = utils::siValue(lm.marginal_covariance);
        if (marginals.has_value() && solved_state.contains(lm_var)) {
            if (const std::optional<Eigen::Matrix2d> m_cov =
                    marginals->landmark_covariance(lm_var)) {
                lm_cov_m2 = geometry::condition_covariance_2d(
                    *m_cov,
                    this->config_.observation.min_landmark_positional_sigma
                );
            }
        }

        result.optimized_landmarks.push_back(mapping::OptimizedLandmarkEstimate{
            .id = lm.id,
            .position = lm_pos,
            .marginal_covariance = utils::cov2d(lm_cov_m2)
        });
    }

    if (opt_summary.succeeded()) {
        if (this->warm_start_state_.empty() || !closed_loop_anchored) {
            this->warm_start_state_ = std::move(solved_state);
        } else {
            for (const slam::State::VariableEntry& entry : solved_state.entries()) {
                if (std::holds_alternative<slam::Pose2dBlock>(entry.storage)) {
                    this->warm_start_state_.set_pose(
                        entry.id,
                        std::get<slam::Pose2dBlock>(entry.storage).value()
                    );
                } else if (std::holds_alternative<slam::Landmark2dBlock>(entry.storage)) {
                    this->warm_start_state_.set_landmark(
                        entry.id,
                        std::get<slam::Landmark2dBlock>(entry.storage).value()
                    );
                }
            }
            if (bridged_reloc_gap_start.has_value()) {
                for (size_t j = *bridged_reloc_gap_start + 1;
                     j + 1 < result.optimized_trajectory.size();
                     ++j) {
                    const utils::VariableId bridged_var =
                        slam::pose_variable_id(result.optimized_trajectory[j].pose_id);
                    if (bridged_var.is_valid()) {
                        this->warm_start_state_.set_pose(
                            bridged_var,
                            result.optimized_trajectory[j].world_from_vehicle
                        );
                    }
                }
            }
        }
        this->relocalization_.update_anchors_after_solve(
            trajectory,
            landmarks,
            loop_closure,
            closed_loop_anchored,
            this->warm_start_state_,
            this->config_.windowing
        );
    }

    this->closure_tracker_.update_after_solve(
        latest_frame,
        this->config_.cadence.closure_reopt_cooldown_frames,
        result.optimized_trajectory,
        result.optimized_landmarks,
        loop_closure
    );
    result.closure_correction = this->closure_tracker_.snapshot();

    result.diagnostics = SlamOptimizationDiagnostics{
        .optimized_this_frame = true,
        .status = opt_summary.status,
        .active_pose_variables = problem.pose_variable_count,
        .total_trajectory_poses = result.optimized_trajectory.size(),
        .landmark_variables = problem.landmark_variable_count,
        .cone_factors = problem.cone_factor_count,
        .relative_pose_factors = problem.relative_pose_factor_count,
        .iterations = opt_summary.iterations,
        .initial_cost = opt_summary.initial_cost,
        .final_cost = opt_summary.final_cost
    };

    this->relocalization_.record_verified_pose(
        trajectory.size(),
        loop_closure,
        this->config_.relocalization
    );

    // Cache trajectory, current pose, diagnostics, and shared closure snapshot; leave cached
    // optimized_landmarks empty so non-optimizing frames never emit stale landmark estimates.
    this->latest_result_.optimized_trajectory = result.optimized_trajectory;
    this->latest_result_.optimized_landmarks.clear();
    this->latest_result_.current_pose = result.current_pose;
    this->latest_result_.current_pose_covariance = result.current_pose_covariance;
    this->latest_result_.diagnostics = result.diagnostics;
    this->latest_result_.closure_correction = result.closure_correction;
    return result;
}

} // namespace estimator

#include "estimator/slam_backend.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "slam/marginal_covariance.hpp"
#include "slam/variable_ids.hpp"
#include "utils/ids.hpp"

namespace estimator {

namespace {

// Computes signed forward arc displacement $\text{sign}(\Delta x)\,\|\Delta\mathbf{t}\|_2$ for a relative pose step.
[[nodiscard]] double signed_planar_displacement_m(const geometry::Pose2d& rel_pose) noexcept {
    const double dx_m = utils::siValue(rel_pose.x());
    const double sign = (dx_m >= 0.0) ? 1.0 : -1.0;
    return sign * utils::siValue(utils::norm(rel_pose.translation));
}

// Synchronizes per-node instantaneous and smoothed velocities with the SLAM-optimized trajectory poses
// using a Huber-gated trailing window so systematic SLAM scale/drift corrections propagate into speed
// while single-frame landmark-subset switching jitter and loop-closure gauge snaps are suppressed.
void synchronize_optimized_trajectory_kinematics(
    std::vector<odometry::TrajectoryNode>& opt_trajectory,
    const std::vector<odometry::TrajectoryNode>& raw_trajectory,
    const SlamBackendConfig& config
) noexcept {
    const size_t n = std::min(opt_trajectory.size(), raw_trajectory.size());
    if (n < 2) {
        return;
    }

    struct StepVelocityCorrection {
        bool valid{false};
        double dt_s{0.0};
        double dv_mps{0.0};
        double dw_rads{0.0};
    };
    std::vector<StepVelocityCorrection> step_corrections(n);

    const double max_step_dv_mps = utils::siValue(config.max_kinematic_sync_dv);
    const double max_step_dw_rads = utils::siValue(config.max_kinematic_sync_dw);

    for (size_t k = 1; k < n; ++k) {
        const geometry::Pose2d opt_rel = geometry::Pose2d::between(
            opt_trajectory[k - 1].world_from_vehicle,
            opt_trajectory[k].world_from_vehicle
        );
        opt_trajectory[k].relative_motion = opt_rel;

        const double dt_s = utils::siValue(
            opt_trajectory[k].timestamp - opt_trajectory[k - 1].timestamp
        );
        const double min_sync_dt_s = utils::siValue(config.kinematic_sync_min_dt);
        const double max_sync_dt_s = utils::siValue(config.kinematic_sync_max_dt);
        if (!opt_trajectory[k].pose_observable || dt_s <= min_sync_dt_s || dt_s > max_sync_dt_s) {
            continue;
        }

        const geometry::Pose2d raw_rel = geometry::Pose2d::between(
            raw_trajectory[k - 1].world_from_vehicle,
            raw_trajectory[k].world_from_vehicle
        );
        const double opt_ds_m = signed_planar_displacement_m(opt_rel);
        const double raw_ds_m = signed_planar_displacement_m(raw_rel);
        const double raw_dv_mps = (opt_ds_m - raw_ds_m) / dt_s;
        const double raw_dw_rads =
            utils::siValue(geometry::wrap_angle(opt_rel.yaw - raw_rel.yaw)) / dt_s;

        step_corrections[k] = StepVelocityCorrection{
            .valid = true,
            .dt_s = dt_s,
            .dv_mps = std::clamp(raw_dv_mps, -max_step_dv_mps, max_step_dv_mps),
            .dw_rads = std::clamp(raw_dw_rads, -max_step_dw_rads, max_step_dw_rads)
        };
    }

    const size_t window_size = std::max<size_t>(1, config.kinematic_sync_window_frames);
    const double huber_dv_mps = utils::siValue(config.kinematic_sync_huber_dv);
    const double huber_dw_rads = utils::siValue(config.kinematic_sync_huber_dw);

    for (size_t k = 1; k < n; ++k) {
        if (!step_corrections[k].valid) {
            continue;
        }

        const size_t start_idx = (k >= window_size) ? (k + 1 - window_size) : 1;
        double sum_wv = 0.0;
        double sum_wv_dv = 0.0;
        double sum_ww = 0.0;
        double sum_ww_dw = 0.0;

        for (size_t j = start_idx; j <= k; ++j) {
            if (!step_corrections[j].valid) {
                continue;
            }
            const double dv = step_corrections[j].dv_mps;
            const double abs_dv = std::abs(dv);
            const double w_v = step_corrections[j].dt_s *
                ((abs_dv <= huber_dv_mps) ? 1.0 : (huber_dv_mps / abs_dv));
            sum_wv += w_v;
            sum_wv_dv += w_v * dv;

            const double dw = step_corrections[j].dw_rads;
            const double abs_dw = std::abs(dw);
            const double w_w = step_corrections[j].dt_s *
                ((abs_dw <= huber_dw_rads) ? 1.0 : (huber_dw_rads / abs_dw));
            sum_ww += w_w;
            sum_ww_dw += w_w * dw;
        }

        const double mean_dv_mps = (sum_wv > 1.0e-9) ? (sum_wv_dv / sum_wv) : 0.0;
        const double mean_dw_rads = (sum_ww > 1.0e-9) ? (sum_ww_dw / sum_ww) : 0.0;

        opt_trajectory[k].instantaneous_speed = utils::speed(std::max(
            0.0,
            utils::siValue(raw_trajectory[k].instantaneous_speed) + mean_dv_mps
        ));
        opt_trajectory[k].smoothed_speed = utils::speed(std::max(
            0.0,
            utils::siValue(raw_trajectory[k].smoothed_speed) + mean_dv_mps
        ));
        opt_trajectory[k].instantaneous_yaw_rate = utils::angularSpeed(
            utils::siValue(raw_trajectory[k].instantaneous_yaw_rate) + mean_dw_rads
        );
        opt_trajectory[k].smoothed_yaw_rate = utils::angularSpeed(
            utils::siValue(raw_trajectory[k].smoothed_yaw_rate) + mean_dw_rads
        );
    }
}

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

// Builds a LoopClosureCorrectionSnapshot comparing the pre-closure baseline against the optimized result.
[[nodiscard]] LoopClosureCorrectionSnapshot build_closure_correction_snapshot(
    uint64_t closure_frame_index,
    const std::vector<geometry::Pose2d>& pre_closure_poses,
    const std::unordered_map<utils::LandmarkId, utils::Position2d>& pre_closure_landmarks,
    const std::vector<odometry::TrajectoryNode>& optimized_trajectory,
    const std::vector<mapping::OptimizedLandmarkEstimate>& optimized_landmarks,
    const loop_closure::LoopClosureResult& loop_closure
) {
    LoopClosureCorrectionSnapshot snap;
    if (pre_closure_poses.empty() || optimized_trajectory.empty()) {
        return snap;
    }

    snap.has_correction = true;
    snap.closure_frame_index = closure_frame_index;

    snap.before_trajectory_positions.reserve(pre_closure_poses.size());
    for (const geometry::Pose2d& pose : pre_closure_poses) {
        snap.before_trajectory_positions.push_back(pose.translation);
    }

    snap.after_trajectory_positions.reserve(optimized_trajectory.size());
    for (const odometry::TrajectoryNode& node : optimized_trajectory) {
        snap.after_trajectory_positions.push_back(node.world_from_vehicle.translation);
    }

    const geometry::Pose2d& before_tail = pre_closure_poses.back();
    const geometry::Pose2d& after_tail = optimized_trajectory.back().world_from_vehicle;
    const utils::Length graph_trans_shift = utils::length(
        (utils::siValue(after_tail.translation) - utils::siValue(before_tail.translation)).norm()
    );
    const utils::Angle graph_yaw_shift = utils::angle(
        std::abs(utils::siValue(geometry::wrap_angle(after_tail.yaw - before_tail.yaw)))
    );

    snap.pose_translation_correction = loop_closure.is_verified()
        ? std::max(graph_trans_shift, loop_closure.diagnostics.pose_translation_correction)
        : graph_trans_shift;
    snap.pose_yaw_correction = loop_closure.is_verified()
        ? std::max(graph_yaw_shift, utils::abs(loop_closure.diagnostics.pose_yaw_correction))
        : graph_yaw_shift;

    std::vector<double> landmark_shifts_m;
    landmark_shifts_m.reserve(optimized_landmarks.size());
    snap.landmark_corrections.reserve(optimized_landmarks.size());

    for (const mapping::OptimizedLandmarkEstimate& est : optimized_landmarks) {
        const auto it = pre_closure_landmarks.find(est.id);
        if (it == pre_closure_landmarks.end()) {
            continue;
        }
        const double shift_m =
            (utils::siValue(est.position) - utils::siValue(it->second)).norm();
        landmark_shifts_m.push_back(shift_m);
        snap.landmark_corrections.push_back(LandmarkCorrectionVector{
            .id = est.id,
            .before_position = it->second,
            .after_position = est.position
        });
    }

    if (!landmark_shifts_m.empty()) {
        std::ranges::sort(landmark_shifts_m);
        snap.max_landmark_shift = utils::length(landmark_shifts_m.back());
        const size_t mid = landmark_shifts_m.size() / 2;
        const double median_m = (landmark_shifts_m.size() % 2 == 1)
            ? landmark_shifts_m[mid]
            : 0.5 * (landmark_shifts_m[mid - 1] + landmark_shifts_m[mid]);
        snap.median_landmark_shift = utils::length(median_m);
    }

    return snap;
}

// Smoothly bridges intermediate poses `(k_prev, k_curr)` between two fixed SE(2) endpoints using
// uniform per-step yaw-rate correction along the raw odometry chain plus linear endpoint translation closure.
void interpolate_se2_trajectory_span(
    std::vector<odometry::TrajectoryNode>& opt_trajectory,
    const std::vector<odometry::TrajectoryNode>& raw_trajectory,
    size_t k_prev,
    size_t k_curr
) noexcept {
    if (k_curr <= k_prev + 1 ||
        k_curr >= opt_trajectory.size() ||
        k_curr >= raw_trajectory.size()) {
        return;
    }

    geometry::Pose2d open_chain = opt_trajectory[k_prev].world_from_vehicle;
    for (size_t j = k_prev + 1; j <= k_curr; ++j) {
        open_chain = open_chain.compose(raw_trajectory[j].relative_motion);
    }
    const geometry::Pose2d& target_end = opt_trajectory[k_curr].world_from_vehicle;
    const double inv_span = 1.0 / static_cast<double>(k_curr - k_prev);
    const utils::Angle dyaw_per_step = utils::angle(
        inv_span * utils::siValue(geometry::wrap_angle(target_end.yaw - open_chain.yaw))
    );

    geometry::Pose2d arc_chain = opt_trajectory[k_prev].world_from_vehicle;
    for (size_t j = k_prev + 1; j <= k_curr; ++j) {
        geometry::Pose2d corrected_step = raw_trajectory[j].relative_motion;
        corrected_step.yaw = geometry::wrap_angle(corrected_step.yaw + dyaw_per_step);
        arc_chain = arc_chain.compose(corrected_step);
        if (j < k_curr) {
            opt_trajectory[j].world_from_vehicle = arc_chain;
        }
    }

    const Eigen::Vector2d dt_err_m =
        utils::siValue(target_end.translation) - utils::siValue(arc_chain.translation);
    for (size_t j = k_prev + 1; j < k_curr; ++j) {
        const double alpha = static_cast<double>(j - k_prev) * inv_span;
        geometry::Pose2d& interp_pose = opt_trajectory[j].world_from_vehicle;
        interp_pose.translation = utils::pos2d(
            utils::siValue(interp_pose.translation) + alpha * dt_err_m
        );
    }
}

} // namespace

SlamBackend::SlamBackend(const SlamBackendConfig& config)
    : config_(config) {}

void SlamBackend::reset() noexcept {
    this->warm_start_state_.clear();
    this->latest_result_ = SlamBackendResult{};
    this->has_active_closure_baseline_ = false;
    this->closure_snapshot_finalized_ = false;
    this->full_lap_closure_optimized_ = false;
    this->closure_trigger_frame_ = 0;
    this->last_closure_opt_frame_ = 0;
    this->closed_loop_window_min_pose_index_ = 0;
    this->last_verified_pose_index_.reset();
    this->pre_closure_trajectory_poses_.clear();
    this->pre_closure_landmark_positions_.clear();
    this->anchored_landmark_positions_.clear();
}

geometry::Pose2d SlamBackend::predict_world_pose(
    const odometry::OdometryResult& odometry_result
) const noexcept {
    if (this->latest_result_.optimized_trajectory.empty() ||
        odometry_result.frame_index <= 1 ||
        !odometry_result.latest_node.has_value() ||
        this->latest_result_.optimized_trajectory.back().frame_index >=
            odometry_result.frame_index) {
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

    // Retire any newly Rejected landmarks from backend warm-start, post-lap anchor, and cached result state.
    std::unordered_set<utils::LandmarkId> inactive_landmark_ids;
    for (const mapping::GlobalLandmark& lm : landmarks) {
        if (lm.is_active()) {
            continue;
        }
        const utils::VariableId lm_var = slam::landmark_variable_id(lm.id);
        if (lm_var.is_valid()) {
            (void)this->warm_start_state_.erase(lm_var);
            (void)this->anchored_landmark_positions_.erase(lm_var);
        }
        inactive_landmark_ids.insert(lm.id);
    }
    if (!inactive_landmark_ids.empty() && !this->latest_result_.optimized_landmarks.empty()) {
        std::erase_if(
            this->latest_result_.optimized_landmarks,
            [&](const mapping::OptimizedLandmarkEstimate& opt_lm) {
                return inactive_landmark_ids.contains(opt_lm.id);
            }
        );
    }

    const uint64_t latest_frame = trajectory.back().frame_index;
    const uint64_t cadence = std::max<uint64_t>(1, this->config_.optimize_every_n_frames);
    const bool reobserved_long_term_landmark = has_long_term_landmark_reobservation(
        landmarks,
        latest_frame,
        this->config_.reobservation_min_frame_gap
    );
    const bool cooldown_elapsed =
        (this->last_closure_opt_frame_ == 0) ||
        (latest_frame >=
         this->last_closure_opt_frame_ + this->config_.closure_reopt_cooldown_frames);

    // Distinguish pre-lap global loop-closure events (which trigger full-graph reoptimization to close Lap 1)
    // from post-lap relocalization events (which always stay in anchored sliding-window mode so multi-lap
    // raw odometry drift can never un-anchor or warp the converged Pass-1 map).
    const bool is_post_lap_relocalization =
        this->full_lap_closure_optimized_ &&
        loop_closure.closure_triggered_this_frame &&
        (loop_closure.status == loop_closure::LoopClosureStatus::Verified);
    const bool is_pre_lap_closure_event =
        !this->full_lap_closure_optimized_ &&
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

    // Capture or extend the pre-closure trajectory and landmark baseline when loop closure activates.
    if (has_closure_activity && !this->has_active_closure_baseline_) {
        this->has_active_closure_baseline_ = true;
        this->closure_trigger_frame_ = latest_frame;
        this->pre_closure_trajectory_poses_.clear();
        this->pre_closure_trajectory_poses_.reserve(trajectory.size());

        if (!this->latest_result_.optimized_trajectory.empty() &&
            this->latest_result_.optimized_trajectory.size() <= trajectory.size()) {
            for (const odometry::TrajectoryNode& opt_node :
                 this->latest_result_.optimized_trajectory) {
                this->pre_closure_trajectory_poses_.push_back(opt_node.world_from_vehicle);
            }
            for (size_t k = this->pre_closure_trajectory_poses_.size();
                 k < trajectory.size();
                 ++k) {
                const geometry::Pose2d next_open_pose =
                    this->pre_closure_trajectory_poses_.back().compose(
                        trajectory[k].relative_motion
                    );
                this->pre_closure_trajectory_poses_.push_back(next_open_pose);
            }
        } else {
            for (const odometry::TrajectoryNode& raw_node : trajectory) {
                this->pre_closure_trajectory_poses_.push_back(raw_node.world_from_vehicle);
            }
        }

        this->pre_closure_landmark_positions_.clear();
        this->pre_closure_landmark_positions_.reserve(landmarks.size());
        for (const mapping::GlobalLandmark& lm : landmarks) {
            if (!lm.is_active()) {
                continue;
            }
            const utils::VariableId lm_var = slam::landmark_variable_id(lm.id);
            if (!this->warm_start_state_.empty() &&
                lm_var.is_valid() &&
                this->warm_start_state_.contains(lm_var)) {
                this->pre_closure_landmark_positions_.emplace(
                    lm.id,
                    this->warm_start_state_.landmark(lm_var)
                );
            } else {
                this->pre_closure_landmark_positions_.emplace(lm.id, lm.position);
            }
        }
    } else if (this->has_active_closure_baseline_) {
        if (!this->full_lap_closure_optimized_ &&
            loop_closure.closure_triggered_this_frame &&
            cooldown_elapsed) {
            this->closure_trigger_frame_ = latest_frame;
            this->closure_snapshot_finalized_ = false;
        }
        if (!this->closure_snapshot_finalized_) {
            while (this->pre_closure_trajectory_poses_.size() < trajectory.size()) {
                const size_t k = this->pre_closure_trajectory_poses_.size();
                const geometry::Pose2d next_open_pose =
                    this->pre_closure_trajectory_poses_.back().compose(
                        trajectory[k].relative_motion
                    );
                this->pre_closure_trajectory_poses_.push_back(next_open_pose);
            }
            for (const mapping::GlobalLandmark& lm : landmarks) {
                if (lm.is_active() && !this->pre_closure_landmark_positions_.contains(lm.id)) {
                    this->pre_closure_landmark_positions_.emplace(lm.id, lm.position);
                }
            }
        }
    }

    const bool should_optimize =
        this->latest_result_.optimized_trajectory.empty() ||
        trajectory.size() <= 2 ||
        is_discrete_closure_event ||
        (latest_frame % cadence == 0);

    if (!should_optimize &&
        this->latest_result_.optimized_trajectory.size() + 1 == trajectory.size()) {
        // Propagate the newest odometry step smoothly onto the latest optimized trajectory between graph solves.
        odometry::TrajectoryNode appended = trajectory.back();
        if (loop_closure.is_verified() &&
            !this->full_lap_closure_optimized_ &&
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
        if (this->has_active_closure_baseline_ && !this->closure_snapshot_finalized_) {
            this->latest_result_.closure_correction.before_trajectory_positions.push_back(
                this->pre_closure_trajectory_poses_.back().translation
            );
            this->latest_result_.closure_correction.after_trajectory_positions.push_back(
                appended.world_from_vehicle.translation
            );
        }
        this->latest_result_.diagnostics.optimized_this_frame = false;
        this->latest_result_.diagnostics.pose_variables =
            this->latest_result_.optimized_trajectory.size();
        this->latest_result_.diagnostics.landmark_variables =
            this->latest_result_.optimized_landmarks.size();
        if (loop_closure.is_verified() &&
            (!this->full_lap_closure_optimized_ ||
             loop_closure.diagnostics.active_inter_pass_matches >=
                 this->config_.relocalization_anchor_min_matches)) {
            this->last_verified_pose_index_ = trajectory.size() - 1;
        }
        return this->latest_result_;
    }

    SlamBackendConfig build_cfg = this->config_;
    if (this->full_lap_closure_optimized_ && !this->warm_start_state_.empty()) {
        build_cfg.fix_historical_poses_outside_window = true;
    }

    std::optional<size_t> bridged_reloc_gap_start{};
    if ((is_post_lap_relocalization ||
         loop_closure.closure_triggered_this_frame ||
         (loop_closure.is_verified() && !this->full_lap_closure_optimized_)) &&
        loop_closure.aligned_odometry.frame_index == latest_frame &&
        !this->warm_start_state_.empty()) {
        const geometry::Pose2d& aligned_pose = loop_closure.aligned_odometry.current_pose;
        if (is_post_lap_relocalization && !this->latest_result_.optimized_trajectory.empty()) {
            const geometry::Pose2d predicted_pose =
                this->latest_result_.current_pose.compose(trajectory.back().relative_motion);
            const utils::Length shift_trans =
                utils::distance(aligned_pose.translation, predicted_pose.translation);
            const utils::Angle shift_yaw =
                utils::abs(geometry::wrap_angle(aligned_pose.yaw - predicted_pose.yaw));
            if (shift_trans >= this->config_.relocalization_reset_trans_threshold ||
                shift_yaw >= this->config_.relocalization_reset_yaw_threshold) {
                // Break the closed-loop sliding window cleanly at the relocalized frame so drifted
                // open-loop poses prior to relocalization cannot pull the vehicle back off the map,
                // and mark any unlocalized dropout span since the last verified pose for SE(2) bridging.
                if (this->last_verified_pose_index_.has_value() &&
                    *this->last_verified_pose_index_ + 1 < trajectory.size() - 1) {
                    bridged_reloc_gap_start = *this->last_verified_pose_index_;
                }
                this->closed_loop_window_min_pose_index_ = trajectory.size() - 1;
            }
        }
        const utils::VariableId tail_var =
            slam::pose_variable_id(trajectory.back().pose_id);
        if (tail_var.is_valid()) {
            this->warm_start_state_.set_pose(tail_var, aligned_pose);
        }
    }

    if (build_cfg.fix_historical_poses_outside_window) {
        build_cfg.min_active_pose_index = this->closed_loop_window_min_pose_index_;
    }

    BuiltSlamProblem problem = build_slam_problem(
        trajectory,
        landmarks,
        build_cfg,
        this->warm_start_state_.empty() ? nullptr : &this->warm_start_state_,
        this->anchored_landmark_positions_.empty() ? nullptr : &this->anchored_landmark_positions_
    );

    slam::OptimizerConfig solver_config = this->config_.optimizer;
    if (is_discrete_closure_event) {
        this->last_closure_opt_frame_ = latest_frame;
        if (!build_cfg.fix_historical_poses_outside_window || is_post_lap_relocalization) {
            solver_config.max_iterations = std::max(
                solver_config.max_iterations,
                this->config_.loop_closure_max_iterations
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

    for (size_t k = 0; k < trajectory.size(); ++k) {
        odometry::TrajectoryNode opt_node = trajectory[k];
        const utils::VariableId pose_var = slam::pose_variable_id(opt_node.pose_id);
        if (pose_var.is_valid() && solved_state.contains(pose_var)) {
            opt_node.world_from_vehicle = solved_state.pose(pose_var);
            active_indices.push_back(k);
        } else if (build_cfg.fix_historical_poses_outside_window &&
                   k < this->latest_result_.optimized_trajectory.size() &&
                   this->latest_result_.optimized_trajectory[k].pose_id == opt_node.pose_id) {
            opt_node.world_from_vehicle =
                this->latest_result_.optimized_trajectory[k].world_from_vehicle;
            active_indices.push_back(k);
        } else if (build_cfg.fix_historical_poses_outside_window &&
                   pose_var.is_valid() &&
                   this->warm_start_state_.contains(pose_var)) {
            opt_node.world_from_vehicle = this->warm_start_state_.pose(pose_var);
            active_indices.push_back(k);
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
        result.optimized_trajectory[k] = std::move(opt_node);
    }

    // Smoothly interpolate any intermediate historical poses between strided active keyframes on SE(2),
    // as well as any unlocalized open-loop dropout gap bridged by a post-lap relocalization event.
    for (size_t m = 1; m < active_indices.size(); ++m) {
        interpolate_se2_trajectory_span(
            result.optimized_trajectory,
            trajectory,
            active_indices[m - 1],
            active_indices[m]
        );
    }
    if (bridged_reloc_gap_start.has_value()) {
        interpolate_se2_trajectory_span(
            result.optimized_trajectory,
            trajectory,
            *bridged_reloc_gap_start,
            trajectory.size() - 1
        );
    }

    utils::Position2d min_pos = result.optimized_trajectory.front().world_from_vehicle.translation;
    utils::Position2d max_pos = min_pos;
    for (size_t k = 1; k < result.optimized_trajectory.size(); ++k) {
        const geometry::Pose2d& p = result.optimized_trajectory[k].world_from_vehicle;
        min_pos = utils::vector2(
            std::min(utils::x(min_pos), p.x()),
            std::min(utils::y(min_pos), p.y())
        );
        max_pos = utils::vector2(
            std::max(utils::x(max_pos), p.x()),
            std::max(utils::y(max_pos), p.y())
        );
    }

    synchronize_optimized_trajectory_kinematics(
        result.optimized_trajectory,
        trajectory,
        this->config_
    );

    result.current_pose = result.optimized_trajectory.back().world_from_vehicle;
    result.current_pose_covariance = result.optimized_trajectory.back().pose_covariance;
    result.trajectory_min = min_pos;
    result.trajectory_max = max_pos;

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
                    this->config_.min_landmark_positional_sigma
                );
            }
        }

        std::optional<utils::Angle> opt_created_yaw{};
        if (!lm.observation_history.empty()) {
            const utils::VariableId created_pose_var =
                slam::pose_variable_id(lm.observation_history.front().pose_id);
            if (created_pose_var.is_valid()) {
                if (solved_state.contains(created_pose_var)) {
                    opt_created_yaw = solved_state.pose(created_pose_var).yaw;
                } else if (this->warm_start_state_.contains(created_pose_var)) {
                    opt_created_yaw = this->warm_start_state_.pose(created_pose_var).yaw;
                }
            }
        }

        result.optimized_landmarks.push_back(mapping::OptimizedLandmarkEstimate{
            .id = lm.id,
            .position = lm_pos,
            .marginal_covariance = utils::cov2d(lm_cov_m2),
            .optimized_created_yaw = opt_created_yaw
        });
    }

    if (opt_summary.succeeded()) {
        if (this->warm_start_state_.empty() || !build_cfg.fix_historical_poses_outside_window) {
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
                for (size_t j = *bridged_reloc_gap_start + 1; j + 1 < result.optimized_trajectory.size(); ++j) {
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
        const bool closes_to_start_zone =
            !build_cfg.fix_historical_poses_outside_window &&
            loop_closure.diagnostics.lap_completed;
        if (closes_to_start_zone && !this->full_lap_closure_optimized_) {
            this->full_lap_closure_optimized_ = true;
            this->anchored_landmark_positions_.clear();
            for (const slam::State::VariableEntry& entry : this->warm_start_state_.entries()) {
                if (std::holds_alternative<slam::Landmark2dBlock>(entry.storage)) {
                    this->anchored_landmark_positions_.emplace(
                        entry.id,
                        std::get<slam::Landmark2dBlock>(entry.storage).value()
                    );
                }
            }
        } else if (this->full_lap_closure_optimized_) {
            const size_t window = std::max<size_t>(1, this->config_.closed_loop_sliding_pose_window);
            const uint64_t window_start_frame =
                (trajectory.size() > window)
                    ? trajectory[trajectory.size() - window].frame_index
                    : trajectory.front().frame_index;
            for (const mapping::GlobalLandmark& lm : landmarks) {
                if (lm.status != mapping::LandmarkStatus::Confirmed ||
                    lm.created_frame >= window_start_frame) {
                    continue;
                }
                const utils::VariableId lm_var = slam::landmark_variable_id(lm.id);
                if (lm_var.is_valid() &&
                    !this->anchored_landmark_positions_.contains(lm_var) &&
                    this->warm_start_state_.contains(lm_var)) {
                    this->anchored_landmark_positions_.emplace(
                        lm_var,
                        this->warm_start_state_.landmark(lm_var)
                    );
                }
            }
        }
    }

    if (this->has_active_closure_baseline_) {
        if (!this->closure_snapshot_finalized_) {
            result.closure_correction = build_closure_correction_snapshot(
                this->closure_trigger_frame_,
                this->pre_closure_trajectory_poses_,
                this->pre_closure_landmark_positions_,
                result.optimized_trajectory,
                result.optimized_landmarks,
                loop_closure
            );
            if (loop_closure.is_verified() ||
                latest_frame >=
                    this->closure_trigger_frame_ + this->config_.closure_reopt_cooldown_frames) {
                this->closure_snapshot_finalized_ = true;
            }
        } else {
            result.closure_correction = this->latest_result_.closure_correction;
        }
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

    if (loop_closure.is_verified() &&
        (!this->full_lap_closure_optimized_ ||
         loop_closure.diagnostics.active_inter_pass_matches >=
             this->config_.relocalization_anchor_min_matches)) {
        this->last_verified_pose_index_ = trajectory.size() - 1;
    }

    this->latest_result_ = result;
    return result;
}

} // namespace estimator

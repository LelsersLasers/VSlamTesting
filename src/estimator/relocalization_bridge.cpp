#include "estimator/relocalization_bridge.hpp"

#include <algorithm>
#include <variant>

#include <Eigen/Core>

#include "slam/variable_ids.hpp"
#include "utils/quantities.hpp"

namespace estimator {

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

void RelocalizationBridge::reset() noexcept {
    this->full_lap_closure_optimized_ = false;
    this->closed_loop_window_min_pose_index_ = 0;
    this->last_verified_pose_index_.reset();
    this->anchored_landmark_positions_.clear();
}

void RelocalizationBridge::erase_landmark(utils::VariableId lm_var) noexcept {
    if (lm_var.is_valid()) {
        (void)this->anchored_landmark_positions_.erase(lm_var);
    }
}

std::optional<size_t> RelocalizationBridge::apply_aligned_pose_and_detect_gap(
    const std::vector<odometry::TrajectoryNode>& trajectory,
    const loop_closure::LoopClosureResult& loop_closure,
    bool is_post_lap_relocalization,
    const geometry::Pose2d& latest_optimized_pose,
    bool has_latest_trajectory,
    slam::State& warm_start_state,
    const RelocalizationConfig& config
) {
    std::optional<size_t> bridged_reloc_gap_start{};
    if (trajectory.empty() || warm_start_state.empty()) {
        return bridged_reloc_gap_start;
    }

    const uint64_t latest_frame = trajectory.back().frame_index.value;
    const bool should_seed_tail =
        (is_post_lap_relocalization ||
         loop_closure.relocalized_from_tracking_loss ||
         loop_closure.closure_triggered_this_frame ||
         (loop_closure.is_verified() && !this->full_lap_closure_optimized_)) &&
        (loop_closure.aligned_odometry.frame_index.value == latest_frame);
    if (!should_seed_tail) {
        return bridged_reloc_gap_start;
    }

    const geometry::Pose2d& aligned_pose = loop_closure.aligned_odometry.current_pose;
    const bool post_lap_tracking_recovery =
        this->full_lap_closure_optimized_ && loop_closure.relocalized_from_tracking_loss;
    if ((is_post_lap_relocalization || post_lap_tracking_recovery) && has_latest_trajectory) {
        const geometry::Pose2d predicted_pose =
            latest_optimized_pose.compose(trajectory.back().relative_motion);
        const utils::Length shift_trans =
            utils::distance(aligned_pose.translation, predicted_pose.translation);
        const utils::Angle shift_yaw =
            utils::abs(geometry::wrap_angle(aligned_pose.yaw - predicted_pose.yaw));
        if (post_lap_tracking_recovery ||
            shift_trans >= config.reset_trans_threshold ||
            shift_yaw >= config.reset_yaw_threshold) {
            // Break the closed-loop sliding window cleanly at the relocalized frame so drifted
            // or unlocalized pre-relocalization poses cannot pull the vehicle back off the map,
            // and mark any unlocalized dropout span since the last valid pose for SE(2) bridging.
            std::optional<size_t> gap_start = this->last_verified_pose_index_;
            if (post_lap_tracking_recovery && !gap_start.has_value()) {
                for (size_t prev = trajectory.size() - 1; prev-- > 0;) {
                    if (trajectory[prev].estimator_state != odometry::EstimatorState::Lost) {
                        gap_start = prev;
                        break;
                    }
                }
            }
            if (gap_start.has_value() && *gap_start + 1 < trajectory.size() - 1) {
                bridged_reloc_gap_start = *gap_start;
            }
            this->closed_loop_window_min_pose_index_ = trajectory.size() - 1;
        }
    }

    const utils::VariableId tail_var = slam::pose_variable_id(trajectory.back().pose_id);
    if (tail_var.is_valid()) {
        warm_start_state.set_pose(tail_var, aligned_pose);
    }

    return bridged_reloc_gap_start;
}

void RelocalizationBridge::update_anchors_after_solve(
    const std::vector<odometry::TrajectoryNode>& trajectory,
    const std::vector<mapping::GlobalLandmark>& landmarks,
    const loop_closure::LoopClosureResult& loop_closure,
    bool was_closed_loop_anchored,
    const slam::State& warm_start_state,
    const WindowingConfig& windowing
) {
    const bool closes_to_start_zone =
        !was_closed_loop_anchored && loop_closure.diagnostics.lap_completed;
    if (closes_to_start_zone && !this->full_lap_closure_optimized_) {
        this->full_lap_closure_optimized_ = true;
        this->anchored_landmark_positions_.clear();
        for (const slam::State::VariableEntry& entry : warm_start_state.entries()) {
            if (std::holds_alternative<slam::Landmark2dBlock>(entry.storage)) {
                this->anchored_landmark_positions_.emplace(
                    entry.id,
                    std::get<slam::Landmark2dBlock>(entry.storage).value()
                );
            }
        }
        return;
    }

    if (!this->full_lap_closure_optimized_ || trajectory.empty()) {
        return;
    }

    const size_t window = std::max<size_t>(1, windowing.closed_loop_sliding_pose_window);
    const uint64_t window_start_frame =
        (trajectory.size() > window)
            ? trajectory[trajectory.size() - window].frame_index.value
            : trajectory.front().frame_index.value;
    for (const mapping::GlobalLandmark& lm : landmarks) {
        if (lm.status != mapping::LandmarkStatus::Confirmed ||
            lm.created_frame >= window_start_frame) {
            continue;
        }
        const utils::VariableId lm_var = slam::landmark_variable_id(lm.id);
        if (lm_var.is_valid() &&
            !this->anchored_landmark_positions_.contains(lm_var) &&
            warm_start_state.contains(lm_var)) {
            this->anchored_landmark_positions_.emplace(
                lm_var,
                warm_start_state.landmark(lm_var)
            );
        }
    }
}

void RelocalizationBridge::record_verified_pose(
    size_t trajectory_size,
    const loop_closure::LoopClosureResult& loop_closure,
    const RelocalizationConfig& config
) noexcept {
    if (trajectory_size == 0) {
        return;
    }
    if (loop_closure.is_verified() &&
        (!this->full_lap_closure_optimized_ ||
         loop_closure.diagnostics.active_inter_pass_matches >= config.anchor_min_matches)) {
        this->last_verified_pose_index_ = trajectory_size - 1;
    }
}

} // namespace estimator

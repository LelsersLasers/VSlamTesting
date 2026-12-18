#include "estimator/closure_correction_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "slam/variable_ids.hpp"

namespace estimator {

namespace {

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

} // namespace

std::shared_ptr<const LoopClosureCorrectionSnapshot> empty_closure_correction_snapshot() {
    static const auto kEmpty = std::make_shared<const LoopClosureCorrectionSnapshot>();
    return kEmpty;
}

ClosureCorrectionTracker::ClosureCorrectionTracker()
    : snapshot_(empty_closure_correction_snapshot()) {}

void ClosureCorrectionTracker::reset() noexcept {
    this->has_active_baseline_ = false;
    this->finalized_ = false;
    this->trigger_frame_ = 0;
    this->pre_closure_trajectory_poses_.clear();
    this->pre_closure_landmark_positions_.clear();
    this->snapshot_ = empty_closure_correction_snapshot();
}

void ClosureCorrectionTracker::update_baseline(
    bool has_closure_activity,
    bool is_full_lap_closure_optimized,
    const loop_closure::LoopClosureResult& loop_closure,
    bool cooldown_elapsed,
    uint64_t latest_frame,
    const std::vector<odometry::TrajectoryNode>& trajectory,
    const std::vector<odometry::TrajectoryNode>& latest_optimized_trajectory,
    const std::vector<mapping::GlobalLandmark>& landmarks,
    const slam::State& warm_start_state
) {
    if (has_closure_activity && !this->has_active_baseline_) {
        this->has_active_baseline_ = true;
        this->trigger_frame_ = latest_frame;
        this->pre_closure_trajectory_poses_.clear();
        this->pre_closure_trajectory_poses_.reserve(trajectory.size());

        if (!latest_optimized_trajectory.empty() &&
            latest_optimized_trajectory.size() <= trajectory.size()) {
            for (const odometry::TrajectoryNode& opt_node : latest_optimized_trajectory) {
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
            if (!warm_start_state.empty() &&
                lm_var.is_valid() &&
                warm_start_state.contains(lm_var)) {
                this->pre_closure_landmark_positions_.emplace(
                    lm.id,
                    warm_start_state.landmark(lm_var)
                );
            } else {
                this->pre_closure_landmark_positions_.emplace(lm.id, lm.position);
            }
        }
        return;
    }

    if (!this->has_active_baseline_) {
        return;
    }

    if (!is_full_lap_closure_optimized &&
        loop_closure.closure_triggered_this_frame &&
        cooldown_elapsed) {
        this->trigger_frame_ = latest_frame;
        this->finalized_ = false;
    }
    if (!this->finalized_) {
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

void ClosureCorrectionTracker::append_propagated_pose(const geometry::Pose2d& propagated_pose) {
    if (!this->has_active_baseline_ || this->finalized_ ||
        this->pre_closure_trajectory_poses_.empty()) {
        return;
    }
    auto updated = std::make_shared<LoopClosureCorrectionSnapshot>(*this->snapshot_);
    updated->before_trajectory_positions.push_back(
        this->pre_closure_trajectory_poses_.back().translation
    );
    updated->after_trajectory_positions.push_back(propagated_pose.translation);
    this->snapshot_ = std::move(updated);
}

void ClosureCorrectionTracker::update_after_solve(
    uint64_t latest_frame,
    uint64_t closure_reopt_cooldown_frames,
    const std::vector<odometry::TrajectoryNode>& optimized_trajectory,
    const std::vector<mapping::OptimizedLandmarkEstimate>& optimized_landmarks,
    const loop_closure::LoopClosureResult& loop_closure
) {
    if (!this->has_active_baseline_ || this->finalized_) {
        return;
    }
    this->snapshot_ = std::make_shared<const LoopClosureCorrectionSnapshot>(
        build_closure_correction_snapshot(
            this->trigger_frame_,
            this->pre_closure_trajectory_poses_,
            this->pre_closure_landmark_positions_,
            optimized_trajectory,
            optimized_landmarks,
            loop_closure
        )
    );
    if (loop_closure.is_verified() ||
        latest_frame >= this->trigger_frame_ + closure_reopt_cooldown_frames) {
        this->finalized_ = true;
    }
}

} // namespace estimator

#pragma once

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include "geometry/frames.hpp"
#include "loop_closure/loop_closure_types.hpp"
#include "mapping/landmark_types.hpp"
#include "odometry/monocular_odometry.hpp"
#include "slam/state.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace estimator {

// Before/after world position of a persistent landmark around a loop-closure reoptimization.
struct LandmarkCorrectionVector {
    utils::LandmarkId id{};
    utils::Position2d before_position{utils::pos2d(0.0, 0.0)};
    utils::Position2d after_position{utils::pos2d(0.0, 0.0)};
};

// Snapshot of trajectory and landmark adjustments produced by loop-closure reoptimization.
struct LoopClosureCorrectionSnapshot {
    bool has_correction{false};
    uint64_t closure_frame_index{0};
    utils::Length pose_translation_correction{utils::length(0.0)};
    utils::Angle pose_yaw_correction{utils::angle(0.0)};
    utils::Length median_landmark_shift{utils::length(0.0)};
    utils::Length max_landmark_shift{utils::length(0.0)};
    std::vector<utils::Position2d> before_trajectory_positions{};
    std::vector<utils::Position2d> after_trajectory_positions{};
    std::vector<LandmarkCorrectionVector> landmark_corrections{};
};

// Returns a shared immutable empty snapshot so consumers never observe a null pointer.
[[nodiscard]] std::shared_ptr<const LoopClosureCorrectionSnapshot> empty_closure_correction_snapshot();

// Tracks pre-closure baseline poses/landmarks and publishes an immutable shared_ptr snapshot
// comparing before/after loop-closure reoptimization (zero per-frame vector copies once finalized).
class ClosureCorrectionTracker {
public:
    ClosureCorrectionTracker();

    void reset() noexcept;

    // Captures or extends the pre-closure trajectory and landmark baseline when loop closure activates.
    void update_baseline(
        bool has_closure_activity,
        bool is_full_lap_closure_optimized,
        const loop_closure::LoopClosureResult& loop_closure,
        bool cooldown_elapsed,
        uint64_t latest_frame,
        const std::vector<odometry::TrajectoryNode>& trajectory,
        const std::vector<odometry::TrajectoryNode>& latest_optimized_trajectory,
        const std::vector<mapping::GlobalLandmark>& landmarks,
        const slam::State& warm_start_state
    );

    // Appends a propagated non-optimizing pose to the active unfinalized snapshot via copy-on-write.
    void append_propagated_pose(const geometry::Pose2d& propagated_pose);

    // Rebuilds the before/after correction snapshot after a graph solve and freezes it once verified
    // or after the cooldown window elapses.
    void update_after_solve(
        uint64_t latest_frame,
        uint64_t closure_reopt_cooldown_frames,
        const std::vector<odometry::TrajectoryNode>& optimized_trajectory,
        const std::vector<mapping::OptimizedLandmarkEstimate>& optimized_landmarks,
        const loop_closure::LoopClosureResult& loop_closure
    );

    [[nodiscard]] const std::shared_ptr<const LoopClosureCorrectionSnapshot>& snapshot() const noexcept {
        return this->snapshot_;
    }

private:
    bool has_active_baseline_{false};
    bool finalized_{false};
    uint64_t trigger_frame_{0};
    std::vector<geometry::Pose2d> pre_closure_trajectory_poses_{};
    std::unordered_map<utils::LandmarkId, utils::Position2d> pre_closure_landmark_positions_{};
    std::shared_ptr<const LoopClosureCorrectionSnapshot> snapshot_{};
};

} // namespace estimator

#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "estimator/slam_backend_config.hpp"
#include "geometry/frames.hpp"
#include "loop_closure/loop_closure_types.hpp"
#include "mapping/landmark_types.hpp"
#include "odometry/monocular_odometry.hpp"
#include "slam/state.hpp"
#include "utils/ids.hpp"

namespace estimator {

// Smoothly bridges intermediate poses `(k_prev, k_curr)` between two fixed SE(2) endpoints using
// uniform per-step yaw-rate correction along the raw odometry chain plus linear endpoint translation closure.
void interpolate_se2_trajectory_span(
    std::vector<odometry::TrajectoryNode>& opt_trajectory,
    const std::vector<odometry::TrajectoryNode>& raw_trajectory,
    size_t k_prev,
    size_t k_curr
) noexcept;

// Owns post-lap anchored-map state, sliding-window break indices on large relocalization jumps,
// verified-pose tracking for dropout gap bridging, and confirmed-landmark anchor promotion.
class RelocalizationBridge {
public:
    void reset() noexcept;

    void erase_landmark(utils::VariableId lm_var) noexcept;

    [[nodiscard]] bool is_full_lap_closure_optimized() const noexcept {
        return this->full_lap_closure_optimized_;
    }

    [[nodiscard]] MappingPhase mapping_phase(const slam::State& warm_start_state) const noexcept {
        return (this->full_lap_closure_optimized_ && !warm_start_state.empty())
            ? MappingPhase::ClosedLoopAnchored
            : MappingPhase::OpenLoop;
    }

    [[nodiscard]] size_t min_active_pose_index() const noexcept {
        return this->closed_loop_window_min_pose_index_;
    }

    [[nodiscard]] const AnchoredLandmarkMap& anchored_landmarks() const noexcept {
        return this->anchored_landmark_positions_;
    }

    // Seeds the warm-start tail pose from a verified loop-closure/relocalization alignment and, on
    // large post-lap relocalization shifts, breaks the sliding window cleanly and returns the start
    // index of any unlocalized dropout span that needs SE(2) trajectory bridging.
    [[nodiscard]] std::optional<size_t> apply_aligned_pose_and_detect_gap(
        const std::vector<odometry::TrajectoryNode>& trajectory,
        const loop_closure::LoopClosureResult& loop_closure,
        bool is_post_lap_relocalization,
        const geometry::Pose2d& latest_optimized_pose,
        bool has_latest_trajectory,
        slam::State& warm_start_state,
        const RelocalizationConfig& config
    );

    // Transitions to ClosedLoopAnchored mode after the first Lap-1 closure solve completes and
    // promotes confirmed landmarks older than the active sliding window into the fixed anchor map.
    void update_anchors_after_solve(
        const std::vector<odometry::TrajectoryNode>& trajectory,
        const std::vector<mapping::GlobalLandmark>& landmarks,
        const loop_closure::LoopClosureResult& loop_closure,
        bool was_closed_loop_anchored,
        const slam::State& warm_start_state,
        const WindowingConfig& windowing
    );

    // Records the latest verified pose index so subsequent post-lap relocalizations can bridge dropouts.
    void record_verified_pose(
        size_t trajectory_size,
        const loop_closure::LoopClosureResult& loop_closure,
        const RelocalizationConfig& config
    ) noexcept;

private:
    bool full_lap_closure_optimized_{false};
    size_t closed_loop_window_min_pose_index_{0};
    std::optional<size_t> last_verified_pose_index_{};
    AnchoredLandmarkMap anchored_landmark_positions_{};
};

} // namespace estimator

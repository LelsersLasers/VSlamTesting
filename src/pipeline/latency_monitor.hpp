#pragma once

#include <cstddef>
#include <cstdint>

#include "utils/ids.hpp"
#include "utils/latency_stats.hpp"

namespace pipeline {

// Non-overlapping per-frame wall-clock stage timings (in milliseconds) produced by VslamPipeline.
struct FrameTimings {
    double detection_ms{0.0};        // ROI mask + YOLO 2D detection + ground-plane projection
    double tracking_ms{0.0};         // Local temporal cone tracking & gated Hungarian association
    double odometry_ms{0.0};         // Monocular SE(2) relative pose registration + prediction
    double map_association_ms{0.0};  // Loop-closure matching + global landmark association/fusion/existence
    double optimization_ms{0.0};     // Factor-graph SLAM solve + marginals + optimized landmark sync
    double planning_ms{0.0};         // Track boundary reconstruction & spline fitting (0 when skipped)
    double pipeline_ms{0.0};         // Full VslamPipeline::step() wall-clock duration

    bool optimized_this_frame{false};
    bool reconstructed_track_this_frame{false};

    // Total per-frame data association latency (local tracking + global map / loop-closure association).
    [[nodiscard]] constexpr double association_ms() const noexcept {
        return this->tracking_ms + this->map_association_ms;
    }
};

// Rolling-window and cumulative run latency statistics across all VslamPipeline stages.
struct PipelineLatencySummary {
    utils::LatencyStats detection{};
    utils::LatencyStats tracking_association{};
    utils::LatencyStats map_association{};
    utils::LatencyStats association{};
    utils::LatencyStats odometry{};
    utils::LatencyStats optimization_all{};
    utils::LatencyStats optimization_solve{};
    utils::LatencyStats planning{};
    utils::LatencyStats end_to_end{};

    bool optimized_latest_frame{false};
    bool reconstructed_track_latest_frame{false};
    uint64_t total_frames{0};
    size_t window_frames{0};
    utils::FrameIndex latest_frame_index{};
    utils::FrameIndex latest_optimized_frame_index{};
    utils::FrameIndex latest_planned_frame_index{};
};

// Stateful rolling-window latency monitor owned by VslamPipeline (single-threaded worker ownership).
class PipelineLatencyMonitor {
public:
    explicit PipelineLatencyMonitor(size_t window_frames = 120);

    // Records a single frame's stage timings in O(1) time with zero heap allocations.
    void record(utils::FrameIndex frame_index, const FrameTimings& timings) noexcept;

    // Resets all rolling windows and latest-stage frame indices.
    void reset() noexcept;

    // Computes a complete rolling-window + cumulative summary across all monitored stages.
    [[nodiscard]] PipelineLatencySummary summary() const;

    [[nodiscard]] size_t window_capacity() const noexcept {
        return this->end_to_end_.capacity();
    }

private:
    utils::RollingLatencyWindow detection_;
    utils::RollingLatencyWindow tracking_association_;
    utils::RollingLatencyWindow map_association_;
    utils::RollingLatencyWindow association_;
    utils::RollingLatencyWindow odometry_;
    utils::RollingLatencyWindow optimization_all_;
    utils::RollingLatencyWindow optimization_solve_;
    utils::RollingLatencyWindow planning_;
    utils::RollingLatencyWindow end_to_end_;

    bool optimized_latest_frame_{false};
    bool reconstructed_track_latest_frame_{false};
    utils::FrameIndex latest_frame_index_{};
    utils::FrameIndex latest_optimized_frame_index_{};
    utils::FrameIndex latest_planned_frame_index_{};
};

} // namespace pipeline

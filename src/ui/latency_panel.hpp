#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "ui/frame_snapshot.hpp"
#include "ui/ui_config.hpp"
#include "utils/latency_stats.hpp"

namespace ui {

// Rolling-window tracker for true capture-to-GPU end-to-end display latency (UI thread owned).
class DisplayLatencyTracker {
public:
    explicit DisplayLatencyTracker(size_t window_frames = 120);

    // Records a newly synchronized snapshot's capture-to-GPU latency against its target frame budget.
    void record(double display_e2e_ms, double frame_budget_ms) noexcept;

    // Resets buffered display latency samples and overrun counters while preserving window capacity.
    void reset() noexcept;

    [[nodiscard]] utils::LatencyStats stats() const {
        return this->window_.stats();
    }

    [[nodiscard]] uint64_t window_overrun_count() const noexcept {
        return this->window_overrun_count_;
    }

    [[nodiscard]] uint64_t total_overrun_count() const noexcept {
        return this->total_overrun_count_;
    }

    [[nodiscard]] size_t window_frames() const noexcept {
        return this->overrun_window_count_;
    }

    [[nodiscard]] uint64_t total_frames() const noexcept {
        return this->window_.total_samples();
    }

private:
    utils::RollingLatencyWindow window_;
    std::vector<uint8_t> overrun_ring_{};
    size_t overrun_write_index_{0};
    size_t overrun_window_count_{0};
    uint64_t window_overrun_count_{0};
    uint64_t total_overrun_count_{0};
};

// Draws compact top-bar stage latencies (Det, Assoc, Opt, E2E/Budget) with real-time budget coloring.
void draw_top_latency_summary(
    const VisionFrameData& vision_snapshot,
    const SlamFrameData& slam_snapshot,
    const DisplayLatencyTracker& display_tracker,
    const UiConfig& ui_config
);

// Computes vertical height required by the expandable latency monitor panel when visible.
[[nodiscard]] float compute_latency_panel_height(bool expanded) noexcept;

// Draws the expandable latency monitor panel (stacked budget bar, per-stage table, stage freshness).
void draw_latency_monitor_panel(
    const VisionFrameData& vision_snapshot,
    const SlamFrameData& slam_snapshot,
    const DisplayLatencyTracker& display_tracker,
    const UiConfig& ui_config,
    bool is_paused
);

} // namespace ui

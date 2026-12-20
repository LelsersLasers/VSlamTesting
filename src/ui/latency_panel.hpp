#pragma once

#include "ui/frame_snapshot.hpp"
#include "utils/latency_stats.hpp"

namespace ui {

// Draws compact top-bar stage latencies (Det, Assoc, Opt, E2E).
void draw_top_latency_summary(
    const VisionFrameData& vision_snapshot,
    const SlamFrameData& slam_snapshot,
    const utils::LatencyStats& display_e2e_stats
);

// Computes vertical height required by the expandable latency monitor panel when visible.
[[nodiscard]] float compute_latency_panel_height(bool expanded) noexcept;

// Draws the expandable latency monitor panel (stage breakdown bar, per-stage table, stage freshness).
void draw_latency_monitor_panel(
    const VisionFrameData& vision_snapshot,
    const SlamFrameData& slam_snapshot,
    const utils::LatencyStats& display_e2e_stats,
    bool is_paused
);

} // namespace ui

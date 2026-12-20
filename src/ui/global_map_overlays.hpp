#pragma once

#include <cstdint>
#include <string>

#include <imgui.h>

#include "ui/frame_snapshot.hpp"
#include "ui/map_canvas.hpp"
#include "ui/ui_config.hpp"
#include "utils/quantities.hpp"

namespace ui {

// Returns true when the transient before/after loop-closure overlay is within its display window.
[[nodiscard]] bool is_closure_correction_overlay_active(
    const SlamFrameData& snapshot,
    uint64_t display_frames
) noexcept;

// Draws reconstructed 2D left/right track boundaries, corridor ribbon, gates, outliers, centerline, and cubic spline.
void draw_reconstructed_track_and_spline_2d(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const UiTrackRenderData& track,
    bool show_track_edges,
    bool use_spline_boundaries,
    bool show_raw_chords,
    bool show_spline,
    utils::Length max_rail_segment_length,
    bool show_details = false
);

// Draws transient before/after loop-closure trajectory and landmark shift overlays.
void draw_before_after_closure_correction_2d(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const SlamFrameData& snapshot,
    const GlobalMapUiConfig& gm_cfg
);

// Draws evaluated loop-closure candidate poses and active verified landmark correspondence rays.
void draw_loop_closure_overlays_2d(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const SlamFrameData& snapshot
);

// Draws the top-right landmark/loop-closure/lap/spline status legend on the global map canvas.
void draw_global_map_status_legend(
    ImDrawList* draw_list,
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    const SlamFrameData& snapshot,
    uint64_t closure_overlay_display_frames
);

// Draws the bottom-right speed color-scale bar legend on the global map canvas.
void draw_speed_color_legend(
    ImDrawList* draw_list,
    ImVec2 canvas_max,
    utils::Speed max_color_speed
);

// Computes vertical height of the full-width workspace bottom telemetry bar (compact or expanded).
[[nodiscard]] float compute_workspace_telemetry_bar_height(
    const SlamFrameData& snapshot,
    bool expanded,
    float bar_width
) noexcept;

// Renders the full-width workspace bottom telemetry bar with Telemetry and Latency expand/collapse toggles.
void draw_workspace_telemetry_bar(
    const SlamFrameData& snapshot,
    bool& telemetry_expanded,
    bool& latency_expanded
);

} // namespace ui

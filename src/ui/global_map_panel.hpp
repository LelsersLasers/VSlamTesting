#pragma once

#include <imgui.h>

#include "ui/frame_snapshot.hpp"
#include "ui/ui_config.hpp"

namespace ui {

// Interactive toggle and pan/zoom state for the top-down 2D global SLAM map panel.
struct GlobalMapDisplayOptions {
    bool show_landmarks{true};
    bool show_ellipses{false};
    bool show_track_edges{true};
    bool use_spline_boundaries{true};
    bool show_raw_chords{false};
    bool show_spline{true};
    bool show_trajectory{true};
    bool show_closures{true};
    bool show_labels{false};
    bool show_details{false};

    bool auto_orient{true};
    bool manual_x_right_y_up{true};

    bool manual_view{false};
    double view_center_x_m{0.0};
    double view_center_y_m{0.0};
    float view_px_per_m{8.0f};
};

// Renders the top-down 2D global factor-graph SLAM map in the world frame $\mathcal{F}_w$,
// with auto-landscape framing, interactive pan/zoom, zoom-scaled landmarks, track rails, and spline.
void draw_global_map_panel(
    const char* panel_id,
    const char* title,
    const SlamFrameData& slam_snapshot,
    ImVec2 panel_size,
    GlobalMapDisplayOptions& options,
    const UiConfig& ui_config = {}
);

} // namespace ui

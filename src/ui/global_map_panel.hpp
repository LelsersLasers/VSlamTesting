#pragma once

#include <imgui.h>

#include "ui/frame_snapshot.hpp"
#include "ui/ui_config.hpp"

namespace ui {

// Interactive toggle state for the top-down 2D global SLAM map panel.
struct GlobalMapDisplayOptions {
    bool show_landmarks{true};
    bool show_ellipses{true};
    bool show_track_edges{true};
    bool use_spline_boundaries{true};
    bool show_raw_chords{false};
    bool show_spline{true};
    bool show_trajectory{true};
    bool show_closures{true};
    bool show_labels{true};
};

// Renders the top-down 2D global factor-graph SLAM map in the world frame $\mathcal{F}_w$
// ($+X_w$ up, $+Y_w$ left), displaying persistent landmarks, trajectories, loop closures, and track spline.
void draw_global_map_panel(
    const char* panel_id,
    const char* title,
    const SlamFrameData& slam_snapshot,
    ImVec2 panel_size,
    GlobalMapDisplayOptions& options,
    const UiConfig& ui_config = {}
);

} // namespace ui

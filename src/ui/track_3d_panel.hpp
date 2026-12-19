#pragma once

#include <imgui.h>

#include "ui/frame_snapshot.hpp"
#include "ui/ui_config.hpp"

namespace ui {

// Interactive toggle state for the 3D track view panel.
struct Track3dDisplayOptions {
    bool show_global_cones{true};
    bool show_local_cones{true};
    bool show_ellipses{false};
    bool show_track{true};
    bool spline_boundaries{true};
    bool show_labels{true};
};

// Renders a 3D perspective view from a rigid follow camera mounted behind the ego car,
// displaying ground grid, 2-sigma ellipses, trajectories, reconstructed track, and 3D cones.
void draw_track_3d_panel(
    const char* panel_id,
    const char* title,
    const VisionFrameData& vision_snapshot,
    const SlamFrameData& slam_snapshot,
    ImVec2 panel_size,
    Track3dDisplayOptions& options,
    const UiConfig& ui_config = {}
);

} // namespace ui

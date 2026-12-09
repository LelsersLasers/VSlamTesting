#pragma once

#include <cstdint>
#include <vector>

#include <imgui.h>

#include "tracking/cone_tracker.hpp"
#include "ui/perspective_3d.hpp"
#include "ui/slam_snapshot.hpp"
#include "utils/quantities.hpp"

namespace ui {

// Display constants for the 3D rigid follow-camera track panel.
inline constexpr utils::Length TRACK_3D_GRID_STEP = utils::length(2.0);
inline constexpr utils::Length TRACK_3D_GRID_HALF_SPAN = utils::length(36.0);
inline constexpr double TRACK_3D_ELLIPSE_SIGMA = 2.0;
inline constexpr uint32_t TRACK_3D_MAX_COASTING_FRAMES = 2;
inline constexpr double TRACK_3D_CONE_VISUAL_SCALE = 1.35;

// Interactive toggle state for the 3D track panel.
struct Track3dDisplayOptions {
    bool show_global_cones{true};
    bool show_local_cones{true};
    bool show_ellipses{true};
    bool show_track{true};
    bool spline_boundaries{true};
    bool show_labels{false};
};

// Renders the 3D perspective track view from a rigid follow camera tracking the ego vehicle,
// displaying the world metric grid, trajectory, global cone landmarks, local cone tracks, and $2\sigma$ uncertainty ellipses.
void draw_track_3d_panel(
    const char* panel_id,
    const char* title,
    const std::vector<tracking::ConeTrack>& local_tracks,
    const SlamSnapshot& slam_snapshot,
    ImVec2 panel_size,
    Track3dDisplayOptions& options,
    const UiConfig& ui_config = {}
);

} // namespace ui

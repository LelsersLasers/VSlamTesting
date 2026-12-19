#pragma once

#include <imgui.h>

#include "ui/frame_snapshot.hpp"
#include "ui/perspective_viewport.hpp"
#include "utils/quantities.hpp"

namespace ui {

// Renders ordered Left (Blue) and Right (Yellow) reconstructed track boundaries on the 3D ground plane,
// using smooth $C^2$ corridor splines when available (with optional raw point-to-point chord overlay).
void draw_track_boundaries_3d(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
    const UiTrackRenderData& track,
    utils::Length z_offset = utils::length(0.015),
    float width_px = 2.4f,
    bool draw_dark_outline = false,
    bool use_spline_boundaries = true,
    bool show_raw_cone_chords = false,
    utils::Length max_rail_segment_length = utils::length(11.0)
);

// Renders the fitted smooth centerline cubic spline and 3D directional heading chevrons on the ground plane.
void draw_track_spline_3d(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
    const UiTrackRenderData& track,
    utils::Length z_offset = utils::length(0.022),
    bool draw_dark_outline = false
);

} // namespace ui

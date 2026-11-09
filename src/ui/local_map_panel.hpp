#pragma once

#include <cstdint>
#include <vector>

#include <imgui.h>

#include "mapping/local_cone_mapper.hpp"
#include "utils/quantities.hpp"

namespace ui {

// Adjustable top-down 2D local cone map viewport bounds and display constants.
inline constexpr utils::Length LOCAL_MAP_MIN_X = utils::length(-1.5);
inline constexpr utils::Length LOCAL_MAP_MAX_X = utils::length(25.0);
inline constexpr utils::Length LOCAL_MAP_HALF_Y = utils::length(10.0);
inline constexpr utils::Length LOCAL_MAP_GRID_STEP = utils::length(5.0);
inline constexpr utils::Angle LOCAL_MAP_CAMERA_HFOV = utils::degAngle(90.0);
inline constexpr double LOCAL_MAP_ELLIPSE_SIGMA = 2.0;
inline constexpr int32_t LOCAL_MAP_ELLIPSE_SEGMENTS = 32;

// Renders the top-down 2D local cone map and covariance ellipses inside an ImGui child panel.
void draw_local_map_panel(
    const char* panel_id,
    const char* title,
    const std::vector<mapping::LocalConeObservation>& cones,
    ImVec2 panel_size
);

} // namespace ui

#pragma once

#include <cstdint>

#include <imgui.h>

#include "ui/slam_snapshot.hpp"
#include "utils/quantities.hpp"

namespace ui {

// Display constants for the top-down 2D world trajectory and pose panel.
inline constexpr utils::Length GLOBAL_MAP_MIN_SPAN = utils::length(24.0);
inline constexpr utils::Length GLOBAL_MAP_MARGIN = utils::length(6.0);
inline constexpr utils::Speed GLOBAL_MAP_MAX_COLOR_SPEED = utils::speed(15.0);
inline constexpr double GLOBAL_MAP_ELLIPSE_SIGMA = 2.0;

// Renders the top-down 2D world trajectory colored by estimated speed, current vehicle pose,
// uncertainty ellipses, world-projected cones, and the estimator telemetry bar.
void draw_global_map_panel(
    const char* panel_id,
    const char* title,
    const SlamSnapshot& slam_snapshot,
    const std::vector<odometry::TrajectoryNode>& trajectory,
    ImVec2 panel_size
);

} // namespace ui

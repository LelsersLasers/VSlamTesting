#pragma once

#include <cstdint>

#include <imgui.h>

#include "ui/slam_snapshot.hpp"
#include "ui/ui_config.hpp"
#include "utils/quantities.hpp"

namespace ui {

// Display constants for the top-down 2D world trajectory and pose panel.
inline constexpr utils::Length GLOBAL_MAP_MIN_SPAN = utils::length(24.0);
inline constexpr utils::Length GLOBAL_MAP_MARGIN = utils::length(6.0);
inline constexpr utils::Speed GLOBAL_MAP_MAX_COLOR_SPEED = utils::speed(15.0);
inline constexpr double GLOBAL_MAP_ELLIPSE_SIGMA = 2.0;

// Display toggles for the top-down 2D global map panel.
struct GlobalMapDisplayOptions {
    bool use_spline_boundaries{true};
    bool show_raw_chords{false};
};

// Renders the top-down 2D SLAM-optimized trajectory colored by estimated speed, raw odometry reference path,
// persistent cone landmarks with marginal covariance ellipses, current vehicle pose, and telemetry bar.
void draw_global_map_panel(
    const char* panel_id,
    const char* title,
    const SlamSnapshot& slam_snapshot,
    ImVec2 panel_size,
    GlobalMapDisplayOptions& options,
    const UiConfig& ui_config = {}
);

} // namespace ui

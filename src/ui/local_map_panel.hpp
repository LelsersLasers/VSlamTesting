#pragma once

#include <cstdint>
#include <vector>

#include <imgui.h>

#include "mapping/local_cone_mapper.hpp"
#include "tracking/cone_tracker.hpp"
#include "ui/ui_config.hpp"
#include "utils/quantities.hpp"

namespace ui {

// Adjustable top-down 2D local cone map viewport bounds and display constants.
inline constexpr utils::Length LOCAL_MAP_MIN_X = utils::length(-2.0);
inline constexpr utils::Length LOCAL_MAP_MAX_X = utils::length(30.0);
inline constexpr utils::Length LOCAL_MAP_HALF_Y = utils::length(16.0);
inline constexpr utils::Length LOCAL_MAP_GRID_STEP = utils::length(5.0);
inline constexpr double LOCAL_MAP_ELLIPSE_SIGMA = 2.0;
inline constexpr uint32_t LOCAL_MAP_MAX_COASTING_FRAMES = 2;

// Renders the top-down 2D local cone map, tracked cone IDs, covariance ellipses, and association diagnostics.
void draw_local_map_panel(
    const char* panel_id,
    const char* title,
    const std::vector<tracking::ConeTrack>& tracks,
    const std::vector<tracking::ObservationAssociation>& associations,
    const tracking::TrackingDiagnostics& diagnostics,
    const mapping::CameraCalibration& calibration,
    ImVec2 panel_size,
    const UiConfig& ui_config = {}
);

} // namespace ui

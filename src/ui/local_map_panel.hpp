#pragma once

#include <imgui.h>

#include "camera/camera_calibration.hpp"
#include "ui/frame_snapshot.hpp"
#include "ui/ui_config.hpp"

namespace ui {

// Renders a top-down 2D metric cone map in the ISO 8855 vehicle frame ($+X_v$ up, $+Y_v$ left),
// displaying camera FOV boundaries, Kalman-filtered tracks, uncertainty ellipses, and ambiguity flags.
void draw_local_map_panel(
    const char* panel_id,
    const char* title,
    const VisionFrameData& vision_snapshot,
    const camera::CameraCalibration& calibration,
    ImVec2 panel_size,
    const UiConfig& ui_config = {}
);

} // namespace ui

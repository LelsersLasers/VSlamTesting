#pragma once

#include <imgui.h>

#include "camera/camera_calibration.hpp"
#include "ui/frame_snapshot.hpp"
#include "ui/gl_helpers.hpp"
#include "ui/ui_config.hpp"

namespace ui {

// Interactive toggle state for the 1st-person calibrated 3D AR camera overlay panel.
struct CameraOverlayOptions {
    bool show_local_cones{false};
    bool show_global_cones{true};
    bool show_track_edges{true};
    bool spline_boundaries{true};
    bool show_spline{true};
};

// Renders the original camera video frame overlaid with calibrated 1:1 perspective-projected 3D cones,
// track boundary rails, and the smooth centerline spline.
void draw_camera_overlay_panel(
    const char* panel_id,
    const char* title,
    const FrameTexture& tex,
    const VisionFrameData& vision_snapshot,
    const SlamFrameData& slam_snapshot,
    const camera::CameraCalibration& calibration,
    ImVec2 panel_size,
    CameraOverlayOptions& options,
    const UiConfig& ui_config = {}
);

} // namespace ui

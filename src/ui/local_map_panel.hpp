#pragma once

#include <imgui.h>

#include "camera/camera_calibration.hpp"
#include "ui/frame_snapshot.hpp"
#include "ui/gl_helpers.hpp"
#include "ui/ui_config.hpp"

namespace ui {

// Interactive toggle state for the top-down 2D local BEV map panel.
struct LocalMapDisplayOptions {
    bool show_camera_projection{true};
    bool show_local_cones{true};
    bool show_global_cones{true};
    bool show_ellipses{false};
    bool show_track_edges{true};
    bool spline_boundaries{true};
    bool show_spline{true};
    bool show_labels{true};
};

// Renders a top-down 2D metric BEV map in the ISO 8855 vehicle frame ($+X_v$ up, $+Y_v$ left),
// displaying the post-mask ground-plane camera projection, calibrated camera FOV boundaries,
// local tracked cones, global SLAM landmarks, reconstructed track edges, and centerline spline.
void draw_local_map_panel(
    const char* panel_id,
    const char* title,
    const FrameTexture& bev_tex,
    const VisionFrameData& vision_snapshot,
    const SlamFrameData& slam_snapshot,
    const camera::CameraCalibration& calibration,
    ImVec2 panel_size,
    LocalMapDisplayOptions& options,
    const UiConfig& ui_config = {}
);

} // namespace ui

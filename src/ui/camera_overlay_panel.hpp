#pragma once

#include <cstdint>
#include <vector>

#include <imgui.h>

#include "mapping/local_cone_mapper.hpp"
#include "tracking/cone_tracker.hpp"
#include "ui/gl_helpers.hpp"
#include "ui/slam_snapshot.hpp"
#include "ui/ui_config.hpp"

namespace ui {

inline constexpr uint32_t CAMERA_OVERLAY_MAX_COASTING_FRAMES = 2;

// Interactive toggle state for the top-left calibrated 3D camera overlay panel.
struct CameraOverlayOptions {
    bool show_local_cones{true};
    bool show_global_cones{true};
    bool show_track_edges{true};
    bool spline_boundaries{true};
    bool show_spline{true};
};

// Renders the raw camera video frame overlaid with calibrated 3D-projected track edges,
// centerline spline, persistent global SLAM cones, and active local detected cones.
void draw_camera_overlay_panel(
    const char* panel_id,
    const char* title,
    const FrameTexture& tex,
    const std::vector<tracking::ConeTrack>& local_tracks,
    const SlamSnapshot& slam_snapshot,
    const mapping::CameraCalibration& calibration,
    ImVec2 panel_size,
    CameraOverlayOptions& options,
    const UiConfig& ui_config = {}
);

} // namespace ui

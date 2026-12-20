#pragma once

#include <cstddef>
#include <cstdint>

#include "utils/cone_types.hpp"
#include "utils/quantities.hpp"

namespace ui {

// Extrinsic and intrinsic parameters for the rigid 3rd-person chase camera in the vehicle frame $\mathcal{F}_v$.
struct ChaseCameraConfig {
    utils::Position3d mount_position{utils::pos3d(-4.2, 0.0, 2.1)};
    utils::Angle roll{utils::angle(0.0)};
    utils::Angle pitch{utils::degAngle(18.0)};
    utils::Angle yaw{utils::angle(0.0)};
    utils::Angle hfov{utils::degAngle(70.0)};
    utils::Length near_clip_z{utils::length(0.25)};
    utils::Length far_clip_z{utils::length(72.0)};
};

// Viewport bounds and grid settings for the top-down 2D local cone map panel.
struct LocalMapUiConfig {
    utils::Length min_x{utils::length(-2.0)};
    utils::Length max_x{utils::length(30.0)};
    utils::Length half_y{utils::length(16.0)};
    utils::Length grid_step{utils::length(5.0)};
};

// Viewport bounds and overlay lifetimes for the top-down 2D global SLAM map panel.
struct GlobalMapUiConfig {
    utils::Length min_span{utils::length(24.0)};
    utils::Length margin{utils::length(6.0)};
    uint64_t closure_overlay_display_frames{90};
    uint64_t recent_rejection_display_frames{30};
    utils::Length min_visible_shift{utils::length(0.15)};
};

// 3D rigid follow-camera track panel display settings.
struct Track3dUiConfig {
    ChaseCameraConfig chase_camera{};
    utils::Length grid_step{utils::length(2.0)};
    utils::Length grid_half_span{utils::length(36.0)};
    double cone_visual_scale{1.35};
    utils::Length label_max_depth{utils::length(28.0)};
};

// Calibrated 1st-person 3D AR camera overlay display settings.
struct CameraOverlayUiConfig {
    utils::Length near_clip_z{utils::length(0.20)};
    utils::Length far_clip_z{utils::length(60.0)};
    double cone_top_radius_ratio{0.22};
    float screen_cull_margin_px{140.0f};
    utils::Length track_boundary_z_offset{utils::length(0.0)};
    utils::Length track_spline_z_offset{utils::length(0.01)};
};

// Unified UI and physical visualization configuration (header-only, ImGui/OpenGL-independent).
struct UiConfig {
    int32_t window_width_px{1520};
    int32_t window_height_px{1020};
    uint32_t max_coasting_frames{2};
    double ellipse_sigma{2.0};
    utils::Speed max_color_speed{utils::speed(15.0)};
    utils::Length max_rail_segment_length{utils::length(11.0)};
    size_t latency_window_frames{120};
    double latency_budget_warning_ratio{0.80};
    utils::ConeGeometryConfig cone_geometry{};

    LocalMapUiConfig local_map{};
    GlobalMapUiConfig global_map{};
    Track3dUiConfig track_3d{};
    CameraOverlayUiConfig camera_overlay{};
};

} // namespace ui

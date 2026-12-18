#pragma once

#include <cstdint>
#include <optional>

#include <Eigen/Core>

#include "geometry/camera_transform.hpp"
#include "utils/cone_types.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace camera {

// OpenCV-free integer pixel bounding rectangle.
struct ImageRect {
    int32_t x{0};
    int32_t y{0};
    int32_t width{0};
    int32_t height{0};
};

// OpenCV-free 2D image pixel coordinate.
struct PixelPoint {
    float x{0.0f};
    float y{0.0f};
};

// OpenCV-free 2D cone detection input for ground-plane ray projection.
struct ConeDetection2d {
    utils::DetectionId id{};
    ImageRect bbox{};
    std::optional<PixelPoint> base_uv{};
    utils::ConeColor color{utils::ConeColor::Unknown};
    float confidence{0.0f};

    [[nodiscard]] constexpr PixelPoint base_center() const noexcept {
        if (this->base_uv.has_value()) {
            return *this->base_uv;
        }
        return PixelPoint{
            .x = static_cast<float>(this->bbox.x) + 0.5f * static_cast<float>(this->bbox.width),
            .y = static_cast<float>(this->bbox.y + this->bbox.height)
        };
    }
};

// Camera intrinsic parameters (in pixels) and extrinsic pose in the ISO 8855 vehicle frame.
struct CameraCalibration {
    double fx_px{0.0};
    double fy_px{0.0};
    double cx_px{0.0};
    double cy_px{0.0};
    utils::Angle hfov{utils::angle(0.0)};
    utils::Position3d position{utils::pos3d(0.0, 0.0, 0.0)};
    utils::Angle roll{utils::angle(0.0)};
    utils::Angle pitch{utils::angle(0.0)};
    utils::Angle yaw{utils::angle(0.0)};
    bool metric_scale_verified{false};

    [[nodiscard]] geometry::CameraToVehicleTransform camera_to_vehicle_transform() const {
        return geometry::CameraToVehicleTransform(
            this->position,
            this->roll,
            this->pitch,
            this->yaw
        );
    }

    // Returns true when camera focal lengths and height above ground ($Z_{\text{cam}} > 0$) make metric ground projection observable.
    [[nodiscard]] bool has_observable_metric_scale() const noexcept {
        constexpr utils::Length min_valid_cam_height = utils::length(0.05);
        return this->fx_px > 1.0 &&
               this->fy_px > 1.0 &&
               utils::z(this->position) >= min_valid_cam_height;
    }
};

// Tunable noise parameters for 2D-to-ground uncertainty propagation.
struct UncertaintyConfig {
    double min_pixel_sigma_u_px{2.0};
    double min_pixel_sigma_v_px{2.5};
    double bbox_fraction_sigma{0.08};
    double min_confidence_for_scaling{0.25};
    utils::Area covariance_regularization{utils::area(1.0e-4)};
    utils::Angle dynamic_pitch_sigma{utils::degAngle(0.5)};
    utils::Angle dynamic_roll_sigma{utils::degAngle(0.5)};
    utils::Length max_range{utils::length(60.0)};
    double horizon_ray_z_cutoff{-1.0e-4};
    utils::ConeGeometryConfig cone_geometry{};
};

// Shared vehicle-frame decoupled measurement noise model for monocular cone observations,
// reused across SE(2) visual odometry registration and factor-graph SLAM optimization.
struct ConeNoiseModelConfig {
    utils::Length longitudinal_sigma_floor{utils::length(0.05)};
    utils::Length lateral_sigma_floor{utils::length(0.035)};
    double uncorrelated_radial_lateral_weight{0.0035};
    utils::Area max_observation_variance{utils::area(6.25)};
};

// Single cone observation in the local vehicle ground frame ($Z_v = 0$) with $2 \times 2$ covariance
// and preserved camera-frame pixel measurements (OpenCV-free).
struct LocalConeObservation {
    utils::DetectionId detection_id{};
    utils::Position2d position{utils::pos2d(0.0, 0.0)};
    utils::Covariance2d covariance{utils::cov2d(Eigen::Matrix2d::Identity())};
    utils::ConeColor color{utils::ConeColor::Unknown};
    float confidence{0.0f};
    ImageRect bbox{};
    PixelPoint base_uv{0.0f, 0.0f};
    double sigma_u_px{0.0};
    double sigma_v_px{0.0};
};

// 3D cone frustum projected onto the 2D camera image plane with optional occlusion padding bounds.
struct ProjectedConePixelBox {
    double u_base_px{0.0};
    double v_base_px{0.0};
    double u_top_px{0.0};
    double v_top_px{0.0};
    double u_min_px{0.0};
    double u_max_px{0.0};
    double v_min_px{0.0};
    double v_max_px{0.0};
    double cam_xy_dist_m{0.0};
};

// Returns true if a 2D ground position in the vehicle frame $\mathcal{F}_v$ lies inside the camera's forward field of view.
[[nodiscard]] bool is_within_camera_fov(
    const utils::Position2d& vehicle_pos,
    const CameraCalibration& calibration,
    utils::Length min_x_margin = utils::length(0.25),
    utils::Angle half_angle_margin = utils::degAngle(6.0)
) noexcept;

// Projects a vehicle-frame 2D cone ground center and physical 3D cone frustum (front base contact at Z_v = 0
// and apex at Z_v = H_cone) into camera pixel coordinates and padded 2D bounding bounds.
[[nodiscard]] std::optional<ProjectedConePixelBox> project_cone_frustum_to_pixel_box(
    const utils::Position2d& pos_veh,
    utils::ConeColor color,
    const CameraCalibration& calibration,
    const geometry::CameraToVehicleTransform& cam_to_veh,
    const utils::ConeGeometryConfig& cone_geometry,
    double width_padding_ratio = 0.0,
    double height_padding_ratio = 0.0,
    double min_padding_px = 0.0
) noexcept;

} // namespace camera

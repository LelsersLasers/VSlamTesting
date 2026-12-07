#pragma once

#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <yaml-cpp/yaml.h>

#include "geometry/frames.hpp"
#include "perception/cone_detector.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace mapping {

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

    // Builds the explicit SE(3) rigid transform between camera and vehicle frames.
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
    perception::ConeGeometryConfig cone_geometry{};
};

// Single cone observation in the local vehicle ground frame ($Z_v = 0$) with $2 \times 2$ covariance
// and preserved camera-frame pixel measurements.
struct LocalConeObservation {
    utils::DetectionId detection_id{};
    utils::Position2d position{utils::pos2d(0.0, 0.0)};
    utils::Covariance2d covariance{utils::cov2d(Eigen::Matrix2d::Identity())};
    perception::ConeColor color{perception::ConeColor::Unknown};
    float confidence{0.0f};
    cv::Rect bbox{};
    cv::Point2f base_uv{0.0f, 0.0f};
    double sigma_u_px{0.0};
    double sigma_v_px{0.0};
};

// Loads camera intrinsics and extrinsics from a parsed YAML root node into mp-units quantities.
[[nodiscard]] CameraCalibration load_camera_calibration(const YAML::Node& root);

// Loads camera intrinsics and extrinsics from camera_config.yaml into mp-units quantities.
[[nodiscard]] CameraCalibration load_camera_calibration(const std::string& yaml_path);

// Returns true if a 2D ground position in the vehicle frame $\mathcal{F}_v$ lies inside the camera's forward field of view:
// $$ X_v > X_{\text{cam}} + x_{\text{margin}}, \quad |\text{wrap}(\text{atan2}(Y_v - Y_{\text{cam}}, X_v - X_{\text{cam}}) - \psi_{\text{cam}})| \le \frac{\text{HFOV}}{2} + \psi_{\text{margin}} $$
[[nodiscard]] bool is_within_camera_fov(
    const utils::Position2d& vehicle_pos,
    const CameraCalibration& calibration,
    utils::Length min_x_margin = utils::length(0.25),
    utils::Angle half_angle_margin = utils::degAngle(6.0)
) noexcept;

// Projects 2D cone detections onto the local vehicle ground plane and computes 2D uncertainty.
class LocalConeMapper {
public:
    // Initializes the mapper with camera calibration, explicit SE(3) camera-to-vehicle transform, and noise settings.
    explicit LocalConeMapper(
        const CameraCalibration& calibration,
        const UncertaintyConfig& uncertainty_config = {}
    );

    // Projects 2D bounding-box detections into 2D vehicle-frame positions and covariances.
    [[nodiscard]] std::vector<LocalConeObservation> project(
        const std::vector<perception::ConeDetection>& detections
    ) const;

    // Back-projects a 2D cone ground center ($Z_v = 0$) into its front-base-edge pixel $(u_b, v_b)$
    // by shifting $-r_{\text{cone}}$ toward the camera mount along the horizontal viewing ray,
    // returning std::nullopt if the point lies at/behind the camera optical plane.
    [[nodiscard]] std::optional<cv::Point2f> project_ground_to_pixel(
        const utils::Position2d& ground_pos,
        utils::Length base_radius = perception::SMALL_CONE_BASE_RADIUS
    ) const noexcept;

    // Back-projects a 2D cone ground center ($Z_v = 0$) into its front-base-edge pixel $(u_b, v_b)$
    // using the configured physical base radius for the specified ConeColor.
    [[nodiscard]] std::optional<cv::Point2f> project_ground_to_pixel(
        const utils::Position2d& ground_pos,
        perception::ConeColor color
    ) const noexcept {
        return this->project_ground_to_pixel(
            ground_pos,
            this->uncertainty_config.cone_geometry.base_radius_for(color)
        );
    }

    // Returns the underlying SE(3) camera-to-vehicle transform.
    [[nodiscard]] const geometry::CameraToVehicleTransform& camera_to_vehicle() const noexcept {
        return this->cam_to_veh;
    }

private:
    CameraCalibration calibration;
    UncertaintyConfig uncertainty_config;
    geometry::CameraToVehicleTransform cam_to_veh{};
};

} // namespace mapping

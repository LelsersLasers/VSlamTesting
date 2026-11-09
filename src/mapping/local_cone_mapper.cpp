#include "mapping/local_cone_mapper.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <yaml-cpp/yaml.h>

namespace mapping {

// Builds the 3x3 rotation matrix from OpenCV optical axes to ISO 8855 vehicle axes.
static Eigen::Matrix3d build_camera_to_vehicle_rotation(
    utils::Angle roll,
    utils::Angle pitch,
    utils::Angle yaw
) {
    // Base axis permutation mapping (X_v, Y_v, Z_v) = (Z_c, -X_c, -Y_c).
    Eigen::Matrix3d r_base;
    r_base <<  0.0,  0.0, 1.0,
              -1.0,  0.0, 0.0,
               0.0, -1.0, 0.0;

    // Apply camera mount roll (about +X_v), downward pitch (about +Y_v), and yaw (about +Z_v).
    const Eigen::Matrix3d r_mount = (
        Eigen::AngleAxisd(utils::siValue(yaw), Eigen::Vector3d::UnitZ()) *
        Eigen::AngleAxisd(utils::siValue(pitch), Eigen::Vector3d::UnitY()) *
        Eigen::AngleAxisd(utils::siValue(roll), Eigen::Vector3d::UnitX())
    ).toRotationMatrix();

    return r_mount * r_base;
}

// Intersects the camera ray through (u_px, v_px) with the flat vehicle ground plane Z_v = 0.
static bool project_pixel_to_ground(
    double u_px,
    double v_px,
    utils::Angle roll,
    utils::Angle pitch,
    const CameraCalibration& calibration,
    utils::Position2d& out_position
) {
    // Back-project pixel coordinates into a normalized optical ray in the camera frame.
    const Eigen::Vector3d ray_cam(
        (u_px - calibration.cx_px) / calibration.fx_px,
        (v_px - calibration.cy_px) / calibration.fy_px,
        1.0
    );

    // Rotate the optical ray into the ISO 8855 vehicle frame.
    const Eigen::Matrix3d r_veh_from_cam = build_camera_to_vehicle_rotation(
        roll,
        pitch,
        calibration.yaw
    );
    const Eigen::Vector3d ray_veh = r_veh_from_cam * ray_cam;

    // Reject rays pointing at or above the horizon (non-negative Z_v component).
    if (ray_veh.z() >= -1.0e-4) {
        return false;
    }

    // Intersect ray with the ground plane Z_v = 0 using mp-units Length quantities.
    const utils::Length cam_x = utils::x(calibration.position);
    const utils::Length cam_y = utils::y(calibration.position);
    const utils::Length cam_z = utils::z(calibration.position);
    const double ray_scale = -1.0 / ray_veh.z();

    const utils::Length ground_x = cam_x + cam_z * (ray_scale * ray_veh.x());
    const utils::Length ground_y = cam_y + cam_z * (ray_scale * ray_veh.y());

    // Reject intersections behind the camera.
    if (ground_x <= utils::length(0.0)) {
        return false;
    }

    out_position = utils::vector2(ground_x, ground_y);
    return true;
}

// Propagates pixel and chassis angle uncertainties into a 2x2 ground covariance matrix.
static utils::Covariance2d compute_ground_covariance(
    double u_px,
    double v_px,
    double sigma_u_px,
    double sigma_v_px,
    const CameraCalibration& calibration,
    const UncertaintyConfig& uncertainty_config
) {
    // Perturbation step sizes for central-difference Jacobian evaluation.
    constexpr double delta_px = 0.5;
    const utils::Angle delta_ang = utils::degAngle(0.05);
    const double delta_ang_rad = utils::siValue(delta_ang);

    Eigen::Matrix<double, 2, 4> jacobian = Eigen::Matrix<double, 2, 4>::Zero();
    utils::Position2d pos_plus = utils::pos2d(0.0, 0.0);
    utils::Position2d pos_minus = utils::pos2d(0.0, 0.0);

    // Column 0: partial derivative with respect to horizontal pixel u_b.
    if (project_pixel_to_ground(
            u_px + delta_px,
            v_px,
            calibration.roll,
            calibration.pitch,
            calibration,
            pos_plus
        ) &&
        project_pixel_to_ground(
            u_px - delta_px,
            v_px,
            calibration.roll,
            calibration.pitch,
            calibration,
            pos_minus
        )) {
        jacobian.col(0) =
            (utils::siValue(pos_plus) - utils::siValue(pos_minus)) / (2.0 * delta_px);
    }

    // Column 1: partial derivative with respect to vertical pixel v_b.
    if (project_pixel_to_ground(
            u_px,
            v_px + delta_px,
            calibration.roll,
            calibration.pitch,
            calibration,
            pos_plus
        ) &&
        project_pixel_to_ground(
            u_px,
            v_px - delta_px,
            calibration.roll,
            calibration.pitch,
            calibration,
            pos_minus
        )) {
        jacobian.col(1) =
            (utils::siValue(pos_plus) - utils::siValue(pos_minus)) / (2.0 * delta_px);
    }

    // Column 2: partial derivative with respect to dynamic pitch angle.
    if (project_pixel_to_ground(
            u_px,
            v_px,
            calibration.roll,
            calibration.pitch + delta_ang,
            calibration,
            pos_plus
        ) &&
        project_pixel_to_ground(
            u_px,
            v_px,
            calibration.roll,
            calibration.pitch - delta_ang,
            calibration,
            pos_minus
        )) {
        jacobian.col(2) =
            (utils::siValue(pos_plus) - utils::siValue(pos_minus)) / (2.0 * delta_ang_rad);
    }

    // Column 3: partial derivative with respect to dynamic roll angle.
    if (project_pixel_to_ground(
            u_px,
            v_px,
            calibration.roll + delta_ang,
            calibration.pitch,
            calibration,
            pos_plus
        ) &&
        project_pixel_to_ground(
            u_px,
            v_px,
            calibration.roll - delta_ang,
            calibration.pitch,
            calibration,
            pos_minus
        )) {
        jacobian.col(3) =
            (utils::siValue(pos_plus) - utils::siValue(pos_minus)) / (2.0 * delta_ang_rad);
    }

    // Form the 4x4 diagonal input noise covariance matrix.
    const double sigma_pitch_rad = utils::siValue(uncertainty_config.dynamic_pitch_sigma);
    const double sigma_roll_rad = utils::siValue(uncertainty_config.dynamic_roll_sigma);
    Eigen::Matrix4d input_cov = Eigen::Matrix4d::Zero();
    input_cov(0, 0) = sigma_u_px * sigma_u_px;
    input_cov(1, 1) = sigma_v_px * sigma_v_px;
    input_cov(2, 2) = sigma_pitch_rad * sigma_pitch_rad;
    input_cov(3, 3) = sigma_roll_rad * sigma_roll_rad;

    // Propagate J * Sigma_q * J^T and add a small regularization floor for numerical stability.
    Eigen::Matrix2d cov_m2 = (jacobian * input_cov * jacobian.transpose()).eval();
    cov_m2(0, 0) = std::max(cov_m2(0, 0), 1.0e-4);
    cov_m2(1, 1) = std::max(cov_m2(1, 1), 1.0e-4);

    return utils::cov2d(cov_m2);
}

CameraCalibration load_camera_calibration(const std::string& yaml_path) {
    // Parse intrinsics and extrinsics nodes from the camera configuration YAML file.
    const YAML::Node root = YAML::LoadFile(yaml_path);
    const YAML::Node intr = root["intrinsics"];
    const YAML::Node extr = root["extrinsics"];

    CameraCalibration cal;
    cal.fx_px = intr["fx"].as<double>();
    cal.fy_px = intr["fy"].as<double>();
    cal.cx_px = intr["cx"].as<double>();
    cal.cy_px = intr["cy"].as<double>();
    cal.hfov = utils::degAngle(intr["hfov_deg"].as<double>());

    // Construct camera mount position and orientation using mp-units quantities.
    cal.position = utils::pos3d(
        extr["x_m"].as<double>(),
        extr["y_m"].as<double>(),
        extr["z_m"].as<double>()
    );
    cal.roll = utils::degAngle(extr["roll_deg"].as<double>());
    cal.pitch = utils::degAngle(extr["pitch_deg"].as<double>());
    cal.yaw = utils::degAngle(extr["yaw_deg"].as<double>());

    return cal;
}

LocalConeMapper::LocalConeMapper(
    const CameraCalibration& calibration,
    const UncertaintyConfig& uncertainty_config
)
    : calibration(calibration),
      uncertainty_config(uncertainty_config) {}

std::vector<LocalConeObservation> LocalConeMapper::project(
    const std::vector<perception::ConeDetection>& detections
) const {
    std::vector<LocalConeObservation> observations;
    observations.reserve(detections.size());

    for (const perception::ConeDetection& det : detections) {
        // Project the bounding-box bottom-center pixel onto the flat ground plane.
        const cv::Point2f base_pt = det.base_center();
        utils::Position2d ground_pos = utils::pos2d(0.0, 0.0);
        if (!project_pixel_to_ground(
                static_cast<double>(base_pt.x),
                static_cast<double>(base_pt.y),
                this->calibration.roll,
                this->calibration.pitch,
                this->calibration,
                ground_pos
            )) {
            continue;
        }

        // Discard distant outliers beyond the configured maximum range.
        const utils::Length dist = utils::norm(ground_pos);
        if (dist > this->uncertainty_config.max_range) {
            continue;
        }

        // Scale pixel standard deviations inversely with detection confidence.
        const double conf_scale = 1.0 / std::sqrt(
            std::max(0.25, static_cast<double>(det.confidence))
        );
        const double raw_sigma_u = std::max(
            this->uncertainty_config.min_pixel_sigma_u_px,
            this->uncertainty_config.bbox_fraction_sigma * static_cast<double>(det.bbox.width)
        );
        const double raw_sigma_v = std::max(
            this->uncertainty_config.min_pixel_sigma_v_px,
            this->uncertainty_config.bbox_fraction_sigma * static_cast<double>(det.bbox.height)
        );

        // Compute the 2x2 vehicle-frame position covariance matrix.
        const utils::Covariance2d ground_cov = compute_ground_covariance(
            static_cast<double>(base_pt.x),
            static_cast<double>(base_pt.y),
            raw_sigma_u * conf_scale,
            raw_sigma_v * conf_scale,
            this->calibration,
            this->uncertainty_config
        );

        observations.push_back(LocalConeObservation{
            .position = ground_pos,
            .covariance = ground_cov,
            .color = det.color,
            .confidence = det.confidence
        });
    }

    return observations;
}

} // namespace mapping

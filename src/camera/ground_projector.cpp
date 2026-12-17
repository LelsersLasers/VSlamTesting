#include "camera/ground_projector.hpp"

#include <algorithm>
#include <cmath>
#include <optional>

#include <Eigen/Core>

namespace camera {

namespace {

struct GroundRayIntersection {
    Eigen::Vector3d ray_veh{Eigen::Vector3d::Zero()};
    utils::Position2d position{utils::pos2d(0.0, 0.0)};
};

[[nodiscard]] std::optional<GroundRayIntersection> intersect_pixel_ray_with_ground(
    double u_px,
    double v_px,
    utils::Length cone_radius,
    const geometry::CameraToVehicleTransform& cam_to_veh,
    const CameraCalibration& calibration,
    double horizon_ray_z_cutoff
) noexcept {
    if (!calibration.has_observable_metric_scale()) {
        return std::nullopt;
    }

    const Eigen::Vector3d ray_cam(
        (u_px - calibration.cx_px) / calibration.fx_px,
        (v_px - calibration.cy_px) / calibration.fy_px,
        1.0
    );
    const Eigen::Vector3d ray_veh = cam_to_veh.camera_to_vehicle_ray(ray_cam);

    const double ray_xy_norm = std::hypot(ray_veh.x(), ray_veh.y());
    if (ray_veh.z() >= horizon_ray_z_cutoff || ray_xy_norm <= 1.0e-9) {
        return std::nullopt;
    }

    const utils::Position3d& mount_pos = cam_to_veh.mount_position();
    const utils::Length cam_x = utils::x(mount_pos);
    const utils::Length cam_y = utils::y(mount_pos);
    const utils::Length cam_z = utils::z(mount_pos);
    const double ray_scale = -1.0 / ray_veh.z();

    const utils::Length front_x = cam_x + cam_z * (ray_scale * ray_veh.x());
    const utils::Length front_y = cam_y + cam_z * (ray_scale * ray_veh.y());
    if (front_x <= cam_x) {
        return std::nullopt;
    }

    const utils::Length radius = std::max(utils::length(0.0), cone_radius);
    const double unit_x = ray_veh.x() / ray_xy_norm;
    const double unit_y = ray_veh.y() / ray_xy_norm;
    const utils::Length ground_x = front_x + radius * unit_x;
    const utils::Length ground_y = front_y + radius * unit_y;

    return GroundRayIntersection{
        .ray_veh = ray_veh,
        .position = utils::vector2(ground_x, ground_y)
    };
}

[[nodiscard]] Eigen::Vector2d ground_jacobian_column(
    const Eigen::Vector3d& ray_veh,
    const Eigen::Vector3d& d_ray_veh,
    double cam_z_m,
    double cone_radius_m
) noexcept {
    const double scale = -cam_z_m / (ray_veh.z() * ray_veh.z());
    Eigen::Vector2d col(
        scale * (d_ray_veh.x() * ray_veh.z() - ray_veh.x() * d_ray_veh.z()),
        scale * (d_ray_veh.y() * ray_veh.z() - ray_veh.y() * d_ray_veh.z())
    );

    const double r_xy_sq = ray_veh.x() * ray_veh.x() + ray_veh.y() * ray_veh.y();
    if (cone_radius_m > 0.0 && r_xy_sq > 1.0e-18) {
        const double r_xy_cubed = r_xy_sq * std::sqrt(r_xy_sq);
        const double cross_z =
            ray_veh.x() * d_ray_veh.y() - ray_veh.y() * d_ray_veh.x();
        const double radial_scale = (cone_radius_m * cross_z) / r_xy_cubed;
        col.x() -= radial_scale * ray_veh.y();
        col.y() += radial_scale * ray_veh.x();
    }

    return col;
}

[[nodiscard]] utils::Covariance2d compute_ground_covariance(
    const Eigen::Vector3d& ray_veh,
    double sigma_u_px,
    double sigma_v_px,
    utils::Length cone_radius,
    const geometry::CameraToVehicleTransform& cam_to_veh,
    const CameraCalibration& calibration,
    const UncertaintyConfig& uncertainty_config
) {
    const double cam_z_m = utils::siValue(utils::z(cam_to_veh.mount_position()));
    const double cone_radius_m = std::max(0.0, utils::siValue(cone_radius));
    const Eigen::Matrix3d& r_veh_from_cam = cam_to_veh.rotation_veh_from_cam();

    const Eigen::Vector3d d_ray_du = r_veh_from_cam.col(0) / calibration.fx_px;
    const Eigen::Vector3d d_ray_dv = r_veh_from_cam.col(1) / calibration.fy_px;

    const Eigen::Vector3d cam_pos_m = utils::siValue(cam_to_veh.mount_position());
    const Eigen::Vector3d d_ray_dpitch(ray_veh.z(), 0.0, -ray_veh.x());
    const Eigen::Vector3d d_ray_droll(0.0, -ray_veh.z(), ray_veh.y());
    const Eigen::Vector3d d_cam_dpitch(cam_pos_m.z(), 0.0, -cam_pos_m.x());
    const Eigen::Vector3d d_cam_droll(0.0, -cam_pos_m.z(), cam_pos_m.y());
    const Eigen::Vector2d ray_xy_over_rz = ray_veh.head<2>() / ray_veh.z();

    Eigen::Matrix<double, 2, 4> jacobian;
    jacobian.col(0) = ground_jacobian_column(ray_veh, d_ray_du, cam_z_m, cone_radius_m);
    jacobian.col(1) = ground_jacobian_column(ray_veh, d_ray_dv, cam_z_m, cone_radius_m);
    jacobian.col(2) =
        ground_jacobian_column(ray_veh, d_ray_dpitch, cam_z_m, cone_radius_m) +
        d_cam_dpitch.head<2>() - d_cam_dpitch.z() * ray_xy_over_rz;
    jacobian.col(3) =
        ground_jacobian_column(ray_veh, d_ray_droll, cam_z_m, cone_radius_m) +
        d_cam_droll.head<2>() - d_cam_droll.z() * ray_xy_over_rz;

    const double sigma_pitch_rad = utils::siValue(uncertainty_config.dynamic_pitch_sigma);
    const double sigma_roll_rad = utils::siValue(uncertainty_config.dynamic_roll_sigma);
    const Eigen::Vector4d input_var(
        sigma_u_px * sigma_u_px,
        sigma_v_px * sigma_v_px,
        sigma_pitch_rad * sigma_pitch_rad,
        sigma_roll_rad * sigma_roll_rad
    );

    Eigen::Matrix2d cov_m2 =
        (jacobian * input_var.asDiagonal() * jacobian.transpose()).eval();
    cov_m2.diagonal().array() += utils::siValue(uncertainty_config.covariance_regularization);

    return utils::cov2d(cov_m2);
}

[[nodiscard]] std::optional<LocalConeObservation> project_single_detection(
    const ConeDetection2d& det,
    utils::DetectionId fallback_id,
    const geometry::CameraToVehicleTransform& cam_to_veh,
    const CameraCalibration& calibration,
    const UncertaintyConfig& uncertainty_config
) {
    const utils::DetectionId det_id = det.id.is_valid() ? det.id : fallback_id;
    const PixelPoint base_pt = det.base_center();
    const utils::Length cone_radius =
        uncertainty_config.cone_geometry.base_radius_for(det.color);

    const std::optional<GroundRayIntersection> hit = intersect_pixel_ray_with_ground(
        static_cast<double>(base_pt.x),
        static_cast<double>(base_pt.y),
        cone_radius,
        cam_to_veh,
        calibration,
        uncertainty_config.horizon_ray_z_cutoff
    );
    if (!hit.has_value()) {
        return std::nullopt;
    }

    if (utils::norm(hit->position) > uncertainty_config.max_range) {
        return std::nullopt;
    }

    const double clamped_conf = std::clamp(
        static_cast<double>(det.confidence),
        uncertainty_config.min_confidence_for_scaling,
        1.0
    );
    const double conf_scale = 1.0 / std::sqrt(clamped_conf);
    const double raw_sigma_u = std::max(
        uncertainty_config.min_pixel_sigma_u_px,
        uncertainty_config.bbox_fraction_sigma * static_cast<double>(det.bbox.width)
    );
    const double raw_sigma_v = std::max(
        uncertainty_config.min_pixel_sigma_v_px,
        uncertainty_config.bbox_fraction_sigma * static_cast<double>(det.bbox.height)
    );
    const double sigma_u_px = raw_sigma_u * conf_scale;
    const double sigma_v_px = raw_sigma_v * conf_scale;

    const utils::Covariance2d ground_cov = compute_ground_covariance(
        hit->ray_veh,
        sigma_u_px,
        sigma_v_px,
        cone_radius,
        cam_to_veh,
        calibration,
        uncertainty_config
    );

    return LocalConeObservation{
        .detection_id = det_id,
        .position = hit->position,
        .covariance = ground_cov,
        .color = det.color,
        .confidence = det.confidence,
        .bbox = det.bbox,
        .base_uv = base_pt,
        .sigma_u_px = sigma_u_px,
        .sigma_v_px = sigma_v_px
    };
}

} // namespace

GroundProjector::GroundProjector(
    const CameraCalibration& calibration,
    const UncertaintyConfig& uncertainty_config
)
    : calibration_(calibration),
      uncertainty_config_(uncertainty_config),
      cam_to_veh_(calibration.camera_to_vehicle_transform()) {}

std::vector<LocalConeObservation> GroundProjector::project(
    std::span<const ConeDetection2d> detections
) const {
    uint64_t next_fallback_id = 1;
    for (const ConeDetection2d& det : detections) {
        if (det.id.is_valid()) {
            next_fallback_id = std::max(next_fallback_id, det.id.value + 1);
        }
    }

    std::vector<LocalConeObservation> observations;
    observations.reserve(detections.size());

    for (const ConeDetection2d& det : detections) {
        const utils::DetectionId fallback_id{det.id.is_valid() ? det.id.value : next_fallback_id++};
        if (const std::optional<LocalConeObservation> obs = project_single_detection(
                det,
                fallback_id,
                this->cam_to_veh_,
                this->calibration_,
                this->uncertainty_config_
            )) {
            observations.push_back(*obs);
        }
    }

    return observations;
}

std::optional<PixelPoint> GroundProjector::project_ground_to_pixel(
    const utils::Position2d& ground_pos,
    utils::Length base_radius
) const noexcept {
    const Eigen::Vector2d ground_m = utils::siValue(ground_pos);
    const Eigen::Vector3d mount_m = utils::siValue(this->cam_to_veh_.mount_position());
    const Eigen::Vector2d delta_xy = ground_m - mount_m.head<2>();
    const double dist_xy_m = delta_xy.norm();
    const double radius_m = std::max(0.0, utils::siValue(base_radius));
    if (dist_xy_m <= std::max(1.0e-4, radius_m)) {
        return std::nullopt;
    }

    const Eigen::Vector2d front_xy_m =
        ground_m - (radius_m / dist_xy_m) * delta_xy;
    const utils::Position3d pt_veh =
        utils::pos3d(front_xy_m.x(), front_xy_m.y(), 0.0);
    const Eigen::Vector3d ray_cam =
        utils::siValue(this->cam_to_veh_.vehicle_to_camera_point(pt_veh));
    if (ray_cam.z() <= 1.0e-4) {
        return std::nullopt;
    }

    const double u_px =
        this->calibration_.fx_px * (ray_cam.x() / ray_cam.z()) + this->calibration_.cx_px;
    const double v_px =
        this->calibration_.fy_px * (ray_cam.y() / ray_cam.z()) + this->calibration_.cy_px;

    return PixelPoint{
        .x = static_cast<float>(u_px),
        .y = static_cast<float>(v_px)
    };
}

} // namespace camera

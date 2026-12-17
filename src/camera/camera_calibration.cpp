#include "camera/camera_calibration.hpp"

#include <algorithm>
#include <cmath>

#include "geometry/se2.hpp"

namespace camera {

bool is_within_camera_fov(
    const utils::Position2d& vehicle_pos,
    const CameraCalibration& calibration,
    utils::Length min_x_margin,
    utils::Angle half_angle_margin
) noexcept {
    const utils::Length cam_x = utils::x(calibration.position);
    const utils::Length cam_y = utils::y(calibration.position);
    const utils::Length dx = utils::x(vehicle_pos) - cam_x;
    const utils::Length dy = utils::y(vehicle_pos) - cam_y;

    if (dx <= min_x_margin) {
        return false;
    }

    const utils::Angle bearing = utils::angle(std::atan2(utils::siValue(dy), utils::siValue(dx)));
    const utils::Angle angle_diff = geometry::wrap_angle(bearing - calibration.yaw);
    const utils::Angle half_fov = 0.5 * calibration.hfov + half_angle_margin;

    return utils::abs(angle_diff) <= half_fov;
}

std::optional<ProjectedConePixelBox> project_cone_frustum_to_pixel_box(
    const utils::Position2d& pos_veh,
    utils::ConeColor color,
    const CameraCalibration& calibration,
    const geometry::CameraToVehicleTransform& cam_to_veh,
    const utils::ConeGeometryConfig& cone_geometry,
    double width_padding_ratio,
    double height_padding_ratio,
    double min_padding_px
) noexcept {
    if (!calibration.has_observable_metric_scale()) {
        return std::nullopt;
    }

    const Eigen::Vector2d ground_m = utils::siValue(pos_veh);
    const Eigen::Vector3d mount_m = utils::siValue(cam_to_veh.mount_position());
    const Eigen::Vector2d delta_xy = ground_m - mount_m.head<2>();
    const double dist_xy_m = delta_xy.norm();
    const double radius_m = std::max(0.0, utils::siValue(cone_geometry.base_radius_for(color)));
    const double height_m = std::max(0.05, utils::siValue(cone_geometry.height_for(color)));
    if (dist_xy_m <= std::max(1.0e-3, radius_m)) {
        return std::nullopt;
    }

    const Eigen::Vector2d front_xy_m = ground_m - (radius_m / dist_xy_m) * delta_xy;
    const Eigen::Vector3d ray_base_cam = utils::siValue(
        cam_to_veh.vehicle_to_camera_point(utils::pos3d(front_xy_m.x(), front_xy_m.y(), 0.0))
    );
    const Eigen::Vector3d ray_top_cam = utils::siValue(
        cam_to_veh.vehicle_to_camera_point(utils::pos3d(ground_m.x(), ground_m.y(), height_m))
    );
    if (ray_base_cam.z() <= 1.0e-4 || ray_top_cam.z() <= 1.0e-4) {
        return std::nullopt;
    }

    const double u_base =
        calibration.fx_px * (ray_base_cam.x() / ray_base_cam.z()) + calibration.cx_px;
    const double v_base =
        calibration.fy_px * (ray_base_cam.y() / ray_base_cam.z()) + calibration.cy_px;
    const double u_top =
        calibration.fx_px * (ray_top_cam.x() / ray_top_cam.z()) + calibration.cx_px;
    const double v_top =
        calibration.fy_px * (ray_top_cam.y() / ray_top_cam.z()) + calibration.cy_px;
    if (!std::isfinite(u_base) || !std::isfinite(v_base) ||
        !std::isfinite(u_top) || !std::isfinite(v_top)) {
        return std::nullopt;
    }

    const double half_w_px = std::max(2.0, calibration.fx_px * (radius_m / ray_base_cam.z()));
    const double v_low = std::min(v_top, v_base);
    const double v_high = std::max(v_top, v_base);
    const double box_h_px = std::max(4.0, v_high - v_low);
    const double u_center = 0.5 * (u_base + u_top);
    const double pad_u =
        std::max(0.0, width_padding_ratio) * half_w_px + std::max(0.0, min_padding_px);
    const double pad_v =
        std::max(0.0, height_padding_ratio) * box_h_px + std::max(0.0, min_padding_px);

    return ProjectedConePixelBox{
        .u_base_px = u_base,
        .v_base_px = v_base,
        .u_top_px = u_top,
        .v_top_px = v_top,
        .u_min_px = u_center - half_w_px - pad_u,
        .u_max_px = u_center + half_w_px + pad_u,
        .v_min_px = v_low - pad_v,
        .v_max_px = v_high + pad_v,
        .cam_xy_dist_m = dist_xy_m
    };
}

} // namespace camera

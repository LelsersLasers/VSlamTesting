#include "geometry/camera_transform.hpp"

#include <Eigen/Geometry>

namespace geometry {

namespace {

[[nodiscard]] Eigen::Matrix3d build_camera_to_vehicle_rotation(
    utils::Angle roll,
    utils::Angle pitch,
    utils::Angle yaw
) noexcept {
    // Base axis permutation mapping $(X_v, Y_v, Z_v) = (Z_c, -X_c, -Y_c)$.
    Eigen::Matrix3d r_base;
    r_base <<  0.0,  0.0, 1.0,
              -1.0,  0.0, 0.0,
               0.0, -1.0, 0.0;

    // Apply camera mount roll (about $+X_v$), downward pitch (about $+Y_v$), and yaw (about $+Z_v$).
    const Eigen::Matrix3d r_mount = (
        Eigen::AngleAxisd(utils::siValue(yaw), Eigen::Vector3d::UnitZ()) *
        Eigen::AngleAxisd(utils::siValue(pitch), Eigen::Vector3d::UnitY()) *
        Eigen::AngleAxisd(utils::siValue(roll), Eigen::Vector3d::UnitX())
    ).toRotationMatrix();

    return r_mount * r_base;
}

} // namespace

CameraToVehicleTransform::CameraToVehicleTransform() noexcept
    : mount_pos_veh(utils::pos3d(0.0, 0.0, 0.0)),
      r_veh_from_cam(
          build_camera_to_vehicle_rotation(
              utils::angle(0.0),
              utils::angle(0.0),
              utils::angle(0.0)
          )
      ) {}

CameraToVehicleTransform::CameraToVehicleTransform(
    const utils::Position3d& mount_position,
    utils::Angle roll,
    utils::Angle pitch,
    utils::Angle yaw
)
    : mount_pos_veh(mount_position),
      r_veh_from_cam(build_camera_to_vehicle_rotation(roll, pitch, yaw)) {}

utils::Position3d CameraToVehicleTransform::camera_to_vehicle_point(
    const utils::Position3d& point_cam
) const noexcept {
    const Eigen::Vector3d pt_veh_m =
        this->r_veh_from_cam * utils::siValue(point_cam) +
        utils::siValue(this->mount_pos_veh);
    return utils::pos3d(pt_veh_m);
}

utils::Position3d CameraToVehicleTransform::vehicle_to_camera_point(
    const utils::Position3d& point_veh
) const noexcept {
    const Eigen::Vector3d diff_m =
        utils::siValue(point_veh) - utils::siValue(this->mount_pos_veh);
    const Eigen::Vector3d pt_cam_m = this->r_veh_from_cam.transpose() * diff_m;
    return utils::pos3d(pt_cam_m);
}

Eigen::Vector3d CameraToVehicleTransform::camera_to_vehicle_ray(
    const Eigen::Vector3d& ray_cam
) const noexcept {
    return this->r_veh_from_cam * ray_cam;
}

Eigen::Vector3d CameraToVehicleTransform::vehicle_to_camera_ray(
    const Eigen::Vector3d& ray_veh
) const noexcept {
    return this->r_veh_from_cam.transpose() * ray_veh;
}

} // namespace geometry

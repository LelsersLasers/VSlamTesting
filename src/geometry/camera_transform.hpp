#pragma once

#include <Eigen/Core>

#include "utils/quantities.hpp"

namespace geometry {

// Explicit 3D rigid transform $T_{\text{veh}\leftarrow\text{cam}} \in \text{SE}(3)$ between the OpenCV optical
// camera frame ($\mathcal{F}_c$: $+X_c$ right, $+Y_c$ down, $+Z_c$ forward) and the ISO 8855 vehicle frame
// ($\mathcal{F}_v$: $+X_v$ forward, $+Y_v$ left, $+Z_v$ up, origin on ground below rear axle).
class CameraToVehicleTransform {
public:
    CameraToVehicleTransform() noexcept;

    CameraToVehicleTransform(
        const utils::Position3d& mount_position,
        utils::Angle roll,
        utils::Angle pitch,
        utils::Angle yaw
    );

    [[nodiscard]] utils::Position3d camera_to_vehicle_point(
        const utils::Position3d& point_cam
    ) const noexcept;

    [[nodiscard]] utils::Position3d vehicle_to_camera_point(
        const utils::Position3d& point_veh
    ) const noexcept;

    [[nodiscard]] Eigen::Vector3d camera_to_vehicle_ray(
        const Eigen::Vector3d& ray_cam
    ) const noexcept;

    [[nodiscard]] Eigen::Vector3d vehicle_to_camera_ray(
        const Eigen::Vector3d& ray_veh
    ) const noexcept;

    [[nodiscard]] const utils::Position3d& mount_position() const noexcept {
        return this->mount_pos_veh;
    }

    [[nodiscard]] const Eigen::Matrix3d& rotation_veh_from_cam() const noexcept {
        return this->r_veh_from_cam;
    }

private:
    utils::Position3d mount_pos_veh{utils::pos3d(0.0, 0.0, 0.0)};
    Eigen::Matrix3d r_veh_from_cam{Eigen::Matrix3d::Identity()};
};

} // namespace geometry

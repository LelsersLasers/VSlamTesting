#include "geometry/frames.hpp"

#include <cmath>
#include <numbers>

#include <Eigen/Geometry>

namespace geometry {

namespace {

// Builds the 3x3 rotation matrix mapping OpenCV optical axes to ISO 8855 vehicle axes:
// $$ R_{\text{veh}\leftarrow\text{cam}} = R_z(\psi)\, R_y(\theta)\, R_x(\phi)\, R_{\text{base}} $$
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

utils::Angle wrap_angle(utils::Angle angle) noexcept {
    constexpr double two_pi = 2.0 * std::numbers::pi;
    double wrapped_rad = std::remainder(utils::siValue(angle), two_pi);
    if (wrapped_rad <= -std::numbers::pi) {
        wrapped_rad += two_pi;
    }
    return utils::angle(wrapped_rad);
}

Pose2d Pose2d::identity() noexcept {
    return Pose2d{
        .translation = utils::pos2d(0.0, 0.0),
        .yaw = utils::angle(0.0)
    };
}

Eigen::Matrix2d Pose2d::rotation_matrix() const noexcept {
    const double yaw_rad = utils::siValue(this->yaw);
    const double c = std::cos(yaw_rad);
    const double s = std::sin(yaw_rad);
    Eigen::Matrix2d r_mat;
    r_mat << c, -s,
             s,  c;
    return r_mat;
}

Pose2d Pose2d::inverse() const noexcept {
    const Eigen::Matrix2d r_mat = this->rotation_matrix();
    const Eigen::Vector2d t_inv = -r_mat.transpose() * utils::siValue(this->translation);
    return Pose2d{
        .translation = utils::pos2d(t_inv.x(), t_inv.y()),
        .yaw = wrap_angle(-this->yaw)
    };
}

Pose2d Pose2d::compose(const Pose2d& rhs) const noexcept {
    const Eigen::Vector2d t_composed =
        this->rotation_matrix() * utils::siValue(rhs.translation) +
        utils::siValue(this->translation);
    return Pose2d{
        .translation = utils::pos2d(t_composed.x(), t_composed.y()),
        .yaw = wrap_angle(this->yaw + rhs.yaw)
    };
}

Pose2d Pose2d::between(const Pose2d& from, const Pose2d& to) noexcept {
    return from.inverse().compose(to);
}

utils::Position2d Pose2d::transform_point(
    const utils::Position2d& local_pt
) const noexcept {
    const Eigen::Vector2d pt_m =
        this->rotation_matrix() * utils::siValue(local_pt) +
        utils::siValue(this->translation);
    return utils::pos2d(pt_m.x(), pt_m.y());
}

utils::Position2d Pose2d::inverse_transform_point(
    const utils::Position2d& target_pt
) const noexcept {
    const Eigen::Vector2d diff_m =
        utils::siValue(target_pt) - utils::siValue(this->translation);
    const Eigen::Vector2d local_m = this->rotation_matrix().transpose() * diff_m;
    return utils::pos2d(local_m.x(), local_m.y());
}

utils::Covariance2d Pose2d::transform_covariance(
    const utils::Covariance2d& local_cov
) const noexcept {
    const Eigen::Matrix2d r_mat = this->rotation_matrix();
    const Eigen::Matrix2d rotated =
        (r_mat * utils::siValue(local_cov) * r_mat.transpose()).eval();
    return utils::cov2d(rotated);
}

Pose2d Pose2d::plus(const Eigen::Vector3d& delta) const noexcept {
    const Eigen::Vector2d t_m = utils::siValue(this->translation) + delta.head<2>();
    return Pose2d{
        .translation = utils::pos2d(t_m.x(), t_m.y()),
        .yaw = wrap_angle(this->yaw + utils::angle(delta.z()))
    };
}

Pose2d compose_with_jacobians(
    const Pose2d& a,
    const Pose2d& b,
    Eigen::Matrix3d& jacobian_a,
    Eigen::Matrix3d& jacobian_b
) noexcept {
    const double psi_a = utils::siValue(a.yaw);
    const double c = std::cos(psi_a);
    const double s = std::sin(psi_a);
    const Eigen::Vector2d t_b = utils::siValue(b.translation);

    jacobian_a = Eigen::Matrix3d::Identity();
    jacobian_a(0, 2) = -t_b.x() * s - t_b.y() * c;
    jacobian_a(1, 2) =  t_b.x() * c - t_b.y() * s;

    jacobian_b = Eigen::Matrix3d::Identity();
    jacobian_b(0, 0) =  c;
    jacobian_b(0, 1) = -s;
    jacobian_b(1, 0) =  s;
    jacobian_b(1, 1) =  c;

    return a.compose(b);
}

Eigen::Matrix3d propagate_pose_covariance(
    const Pose2d& a,
    const Eigen::Matrix3d& cov_a,
    const Pose2d& b,
    const Eigen::Matrix3d& cov_b
) noexcept {
    Eigen::Matrix3d j_a;
    Eigen::Matrix3d j_b;
    (void)compose_with_jacobians(a, b, j_a, j_b);
    return (j_a * cov_a * j_a.transpose() + j_b * cov_b * j_b.transpose()).eval();
}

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
    return utils::pos3d(pt_veh_m.x(), pt_veh_m.y(), pt_veh_m.z());
}

utils::Position3d CameraToVehicleTransform::vehicle_to_camera_point(
    const utils::Position3d& point_veh
) const noexcept {
    const Eigen::Vector3d diff_m =
        utils::siValue(point_veh) - utils::siValue(this->mount_pos_veh);
    const Eigen::Vector3d pt_cam_m = this->r_veh_from_cam.transpose() * diff_m;
    return utils::pos3d(pt_cam_m.x(), pt_cam_m.y(), pt_cam_m.z());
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

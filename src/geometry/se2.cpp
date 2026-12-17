#include "geometry/se2.hpp"

#include <cmath>
#include <numbers>

namespace geometry {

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

Eigen::Vector2d Pose2d::forward_unit() const noexcept {
    const double yaw_rad = utils::siValue(this->yaw);
    return Eigen::Vector2d(std::cos(yaw_rad), std::sin(yaw_rad));
}

Eigen::Vector2d Pose2d::left_normal_unit() const noexcept {
    const double yaw_rad = utils::siValue(this->yaw);
    return Eigen::Vector2d(-std::sin(yaw_rad), std::cos(yaw_rad));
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
        .translation = utils::pos2d(t_inv),
        .yaw = wrap_angle(-this->yaw)
    };
}

Pose2d Pose2d::compose(const Pose2d& rhs) const noexcept {
    const Eigen::Vector2d t_composed =
        this->rotation_matrix() * utils::siValue(rhs.translation) +
        utils::siValue(this->translation);
    return Pose2d{
        .translation = utils::pos2d(t_composed),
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
    return utils::pos2d(pt_m);
}

utils::Position2d Pose2d::inverse_transform_point(
    const utils::Position2d& target_pt
) const noexcept {
    const Eigen::Vector2d diff_m =
        utils::siValue(target_pt) - utils::siValue(this->translation);
    const Eigen::Vector2d local_m = this->rotation_matrix().transpose() * diff_m;
    return utils::pos2d(local_m);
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
        .translation = utils::pos2d(t_m),
        .yaw = wrap_angle(this->yaw + utils::angle(delta.z()))
    };
}

Pose2d make_circular_arc_step(utils::Length dx, utils::Angle dpsi) noexcept {
    const double dx_m = utils::siValue(dx);
    const utils::Angle wrapped_dpsi = wrap_angle(dpsi);
    const double dy_m = 0.5 * dx_m * utils::siValue(wrapped_dpsi);
    return Pose2d{
        .translation = utils::pos2d(dx_m, dy_m),
        .yaw = wrapped_dpsi
    };
}

double planar_arc_lateral_defect(
    double dx_m,
    double dy_m,
    double dpsi_rad,
    Eigen::Vector3d* local_jacobian
) noexcept {
    if (local_jacobian != nullptr) {
        *local_jacobian = Eigen::Vector3d(-0.5 * dpsi_rad, 1.0, -0.5 * dx_m);
    }
    return dy_m - 0.5 * dx_m * dpsi_rad;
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

WorldPoseCovariance3d propagate_pose_covariance(
    const Pose2d& a,
    const WorldPoseCovariance3d& cov_a,
    const Pose2d& b,
    const LocalPoseCovariance3d& cov_b
) noexcept {
    return WorldPoseCovariance3d{
        propagate_pose_covariance(a, cov_a.matrix, b, cov_b.matrix)
    };
}

utils::Position2d transform_point_with_jacobians(
    const Pose2d& pose,
    const utils::Position2d& local_pt,
    Eigen::Matrix<double, 2, 3>& jacobian_pose,
    Eigen::Matrix2d& jacobian_pt
) noexcept {
    const double psi = utils::siValue(pose.yaw);
    const double c = std::cos(psi);
    const double s = std::sin(psi);
    const Eigen::Vector2d p_v = utils::siValue(local_pt);

    jacobian_pose << 1.0, 0.0, -p_v.x() * s - p_v.y() * c,
                     0.0, 1.0,  p_v.x() * c - p_v.y() * s;
    jacobian_pt << c, -s,
                   s,  c;

    const Eigen::Vector2d p_w = jacobian_pt * p_v + utils::siValue(pose.translation);
    return utils::pos2d(p_w);
}

utils::Covariance2d propagate_point_covariance(
    const Pose2d& pose,
    const Eigen::Matrix3d& pose_cov,
    const utils::Position2d& local_pt,
    const utils::Covariance2d& local_cov
) noexcept {
    Eigen::Matrix<double, 2, 3> j_pose;
    Eigen::Matrix2d j_pt;
    (void)transform_point_with_jacobians(pose, local_pt, j_pose, j_pt);

    const Eigen::Matrix2d local_cov_m2 = utils::siValue(local_cov);
    const Eigen::Matrix2d total_cov_m2 = (
        j_pose * pose_cov * j_pose.transpose() +
        j_pt * local_cov_m2 * j_pt.transpose()
    ).eval();
    return utils::cov2d(total_cov_m2);
}

utils::Covariance2d propagate_point_covariance(
    const Pose2d& pose,
    const WorldPoseCovariance3d& pose_cov,
    const utils::Position2d& local_pt,
    const utils::Covariance2d& local_cov
) noexcept {
    return propagate_point_covariance(pose, pose_cov.matrix, local_pt, local_cov);
}

Eigen::Matrix3d rotate_pose_covariance_to_world(
    const Pose2d& world_from_vehicle,
    const Eigen::Matrix3d& local_pose_cov
) noexcept {
    Eigen::Matrix3d j_rot = Eigen::Matrix3d::Identity();
    j_rot.topLeftCorner<2, 2>() = world_from_vehicle.rotation_matrix();
    return (j_rot * local_pose_cov * j_rot.transpose()).eval();
}

WorldPoseCovariance3d rotate_pose_covariance_to_world(
    const Pose2d& world_from_vehicle,
    const LocalPoseCovariance3d& local_pose_cov
) noexcept {
    return WorldPoseCovariance3d{
        rotate_pose_covariance_to_world(world_from_vehicle, local_pose_cov.matrix)
    };
}

} // namespace geometry

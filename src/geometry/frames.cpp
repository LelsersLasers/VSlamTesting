#include "geometry/frames.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

#include <Eigen/Eigenvalues>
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

Eigen::Matrix3d rotate_pose_covariance_to_world(
    const Pose2d& world_from_vehicle,
    const Eigen::Matrix3d& local_pose_cov
) noexcept {
    Eigen::Matrix3d j_rot = Eigen::Matrix3d::Identity();
    j_rot.topLeftCorner<2, 2>() = world_from_vehicle.rotation_matrix();
    return (j_rot * local_pose_cov * j_rot.transpose()).eval();
}

Eigen::Matrix2d invert_2x2_spd(
    const Eigen::Matrix2d& mat,
    double min_diag
) noexcept {
    if (!mat.allFinite()) {
        return Eigen::Matrix2d::Zero();
    }
    const double safe_min_diag = std::max(1.0e-12, min_diag);
    const Eigen::Matrix2d sym = 0.5 * (mat + mat.transpose());
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> solver(sym);
    if (solver.info() != Eigen::Success) {
        return Eigen::Matrix2d::Zero();
    }

    Eigen::Vector2d evals = solver.eigenvalues();
    evals(0) = std::max(evals(0), safe_min_diag);
    evals(1) = std::max(evals(1), safe_min_diag);

    const Eigen::Vector2d inv_evals(1.0 / evals(0), 1.0 / evals(1));
    const Eigen::Matrix2d& evecs = solver.eigenvectors();
    return (evecs * inv_evals.asDiagonal() * evecs.transpose()).eval();
}

std::optional<double> mahalanobis_distance_2d(
    const Eigen::Vector2d& residual_m,
    const Eigen::Matrix2d& cov_m2
) noexcept {
    if (!residual_m.allFinite() || !cov_m2.allFinite()) {
        return std::nullopt;
    }
    const Eigen::Matrix2d sym = 0.5 * (cov_m2 + cov_m2.transpose());
    const double det = sym(0, 0) * sym(1, 1) - sym(0, 1) * sym(1, 0);
    if (!std::isfinite(det) || det <= 1.0e-12 || sym(0, 0) <= 0.0 || sym(1, 1) <= 0.0) {
        return std::nullopt;
    }

    Eigen::Matrix2d cov_inv;
    cov_inv(0, 0) =  sym(1, 1) / det;
    cov_inv(1, 1) =  sym(0, 0) / det;
    cov_inv(0, 1) = -sym(0, 1) / det;
    cov_inv(1, 0) = -sym(0, 1) / det;

    const double d2 = residual_m.transpose() * cov_inv * residual_m;
    if (!std::isfinite(d2)) {
        return std::nullopt;
    }
    return std::sqrt(std::max(0.0, d2));
}

Eigen::Matrix2d condition_covariance_2d(
    const Eigen::Matrix2d& raw_cov_m2,
    utils::Length min_positional_sigma,
    double cross_axis_variance_fraction
) noexcept {
    const Eigen::Matrix2d sym = 0.5 * (raw_cov_m2 + raw_cov_m2.transpose());
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> solver(sym);
    if (solver.info() != Eigen::Success) {
        return sym;
    }

    const double min_sigma_m = std::max(0.0, utils::siValue(min_positional_sigma));
    const double min_var_m2 = min_sigma_m * min_sigma_m;
    const double cross_fraction = std::clamp(cross_axis_variance_fraction, 0.0, 1.0);

    Eigen::Vector2d evals = solver.eigenvalues();
    evals(1) = std::max(evals(1), min_var_m2);
    evals(0) = std::max({evals(0), cross_fraction * evals(1), min_var_m2});

    const Eigen::Matrix2d& evecs = solver.eigenvectors();
    return (evecs * evals.asDiagonal() * evecs.transpose()).eval();
}

Eigen::Matrix2d decouple_vehicle_ray_covariance(
    const Eigen::Matrix2d& raw_cov_m2,
    utils::Length longitudinal_sigma_floor,
    utils::Length lateral_sigma_floor,
    double uncorrelated_radial_lateral_weight
) noexcept {
    const double floor_x_m = std::max(0.0, utils::siValue(longitudinal_sigma_floor));
    const double floor_y_m = std::max(0.0, utils::siValue(lateral_sigma_floor));
    const double var_x_raw = std::max(1.0e-9, raw_cov_m2(0, 0));
    const double cond_var_y = std::max(
        1.0e-6,
        raw_cov_m2(1, 1) - (raw_cov_m2(0, 1) * raw_cov_m2(1, 0)) / var_x_raw
    );
    const double radial_var_y = std::max(0.0, raw_cov_m2(1, 1) - cond_var_y);
    const double radial_weight = std::max(0.0, uncorrelated_radial_lateral_weight);

    Eigen::Matrix2d decoupled = Eigen::Matrix2d::Zero();
    decoupled(0, 0) = std::max(1.0e-6, raw_cov_m2(0, 0) + floor_x_m * floor_x_m);
    decoupled(1, 1) = std::max(
        1.0e-6,
        cond_var_y + radial_weight * radial_var_y + floor_y_m * floor_y_m
    );
    return decoupled;
}

Eigen::Matrix2d condition_ray_covariance_2d(
    const Eigen::Matrix2d& raw_cov_m2,
    const utils::Position2d& vehicle_position,
    double radial_variance_scale,
    utils::Length radial_sigma_floor,
    utils::Length bearing_sigma_floor,
    double uncorrelated_radial_bearing_weight,
    const utils::Position2d& ray_origin
) noexcept {
    const Eigen::Vector2d p_m =
        utils::siValue(vehicle_position) - utils::siValue(ray_origin);
    const double r_m = p_m.norm();
    const Eigen::Vector2d u_ray =
        (r_m > 1.0e-6) ? Eigen::Vector2d(p_m / r_m) : Eigen::Vector2d(1.0, 0.0);
    const Eigen::Vector2d n_bear(-u_ray.y(), u_ray.x());

    const Eigen::Matrix2d sym = 0.5 * (raw_cov_m2 + raw_cov_m2.transpose());
    const double raw_var_r = std::max(1.0e-6, (u_ray.transpose() * sym * u_ray)(0, 0));
    const double raw_var_b = std::max(1.0e-6, (n_bear.transpose() * sym * n_bear)(0, 0));

    const double floor_r_m = std::max(0.0, utils::siValue(radial_sigma_floor));
    const double floor_b_m = std::max(0.0, utils::siValue(bearing_sigma_floor));
    const double scale_r = std::max(1.0e-3, radial_variance_scale);
    const double rad_weight = std::max(0.0, uncorrelated_radial_bearing_weight);
    const double radial_var_y = std::max(0.0, raw_var_r * u_ray.y() * u_ray.y());

    const double var_r = std::max(
        1.0e-6,
        scale_r * raw_var_r + floor_r_m * floor_r_m
    );
    const double var_b = std::max(
        1.0e-6,
        raw_var_b + rad_weight * radial_var_y + floor_b_m * floor_b_m
    );

    return (var_r * (u_ray * u_ray.transpose()) +
            var_b * (n_bear * n_bear.transpose())).eval();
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

utils::Length compute_rms_point_spread(
    std::span<const Eigen::Vector2d> points_m
) noexcept {
    if (points_m.size() < 2) {
        return utils::length(0.0);
    }

    Eigen::Vector2d centroid = Eigen::Vector2d::Zero();
    for (const Eigen::Vector2d& pt : points_m) {
        centroid += pt;
    }
    centroid /= static_cast<double>(points_m.size());

    double sum_sq = 0.0;
    for (const Eigen::Vector2d& pt : points_m) {
        sum_sq += (pt - centroid).squaredNorm();
    }
    return utils::length(std::sqrt(sum_sq / static_cast<double>(points_m.size())));
}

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

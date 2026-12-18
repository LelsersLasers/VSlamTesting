#pragma once

#include <Eigen/Core>

#include "utils/quantities.hpp"

namespace geometry {

// Wraps an angle into the principal interval $(-\pi, \pi]$.
[[nodiscard]] utils::Angle wrap_angle(utils::Angle angle) noexcept;

// Frame-tagged $3 \times 3$ $\mathrm{SE}(2)$ pose covariance wrapper providing unit-safe accessors
// for the $2 \times 2$ translational block ($\text{m}^2$) and rotational yaw variance ($\text{rad}^2$).
template <typename FrameTag>
struct PoseCovariance3d {
    Eigen::Matrix3d matrix{Eigen::Matrix3d::Zero()};

    constexpr PoseCovariance3d() noexcept = default;
    constexpr explicit PoseCovariance3d(const Eigen::Matrix3d& m) noexcept : matrix(m) {}

    [[nodiscard]] static PoseCovariance3d zero() noexcept {
        return PoseCovariance3d{Eigen::Matrix3d::Zero()};
    }

    [[nodiscard]] static PoseCovariance3d identity() noexcept {
        return PoseCovariance3d{Eigen::Matrix3d::Identity()};
    }

    [[nodiscard]] utils::Covariance2d translation_covariance() const noexcept {
        return utils::cov2d(this->matrix.topLeftCorner<2, 2>());
    }

    [[nodiscard]] utils::AngularVariance yaw_variance() const noexcept {
        return utils::angularVariance(this->matrix(2, 2));
    }

    [[nodiscard]] bool all_finite() const noexcept {
        return this->matrix.allFinite();
    }

    [[nodiscard]] bool is_zero(double prec = 1.0e-12) const noexcept {
        return this->matrix.isZero(prec);
    }

    [[nodiscard]] double trace() const noexcept {
        return this->matrix.trace();
    }

    [[nodiscard]] double operator()(Eigen::Index row, Eigen::Index col) const noexcept {
        return this->matrix(row, col);
    }

    [[nodiscard]] PoseCovariance3d operator+(const PoseCovariance3d& rhs) const noexcept {
        return PoseCovariance3d{this->matrix + rhs.matrix};
    }

    [[nodiscard]] PoseCovariance3d operator*(double scalar) const noexcept {
        return PoseCovariance3d{scalar * this->matrix};
    }

    [[nodiscard]] friend PoseCovariance3d operator*(
        double scalar,
        const PoseCovariance3d& cov
    ) noexcept {
        return PoseCovariance3d{scalar * cov.matrix};
    }
};

using LocalPoseCovariance3d = PoseCovariance3d<struct LocalVehicleFrameTag>;
using WorldPoseCovariance3d = PoseCovariance3d<struct WorldFrameTag>;

// Planar rigid-body transformation $T \in \text{SE}(2)$ parameterized by translation $(x, y)$ and yaw $\psi$.
// When representing a vehicle pose in the world frame ($T_{w \leftarrow v}$), transform_point maps a
// vehicle-frame point $\mathbf{p}_v$ into world coordinates $\mathbf{p}_w = R(\psi)\,\mathbf{p}_v + \mathbf{t}$.
struct Pose2d {
    utils::Position2d translation{utils::pos2d(0.0, 0.0)};
    utils::Angle yaw{utils::angle(0.0)};

    [[nodiscard]] static Pose2d identity() noexcept;

    [[nodiscard]] utils::Length x() const noexcept {
        return utils::x(this->translation);
    }

    [[nodiscard]] utils::Length y() const noexcept {
        return utils::y(this->translation);
    }

    // Unit heading vector $(\cos\psi, \sin\psi)^\top$.
    [[nodiscard]] Eigen::Vector2d forward_unit() const noexcept;

    // Unit left-normal vector $(-\sin\psi, \cos\psi)^\top$.
    [[nodiscard]] Eigen::Vector2d left_normal_unit() const noexcept;

    [[nodiscard]] Eigen::Matrix2d rotation_matrix() const noexcept;
    [[nodiscard]] Pose2d inverse() const noexcept;
    [[nodiscard]] Pose2d compose(const Pose2d& rhs) const noexcept;

    [[nodiscard]] Pose2d operator*(const Pose2d& rhs) const noexcept {
        return this->compose(rhs);
    }

    [[nodiscard]] static Pose2d between(const Pose2d& from, const Pose2d& to) noexcept;

    [[nodiscard]] utils::Position2d transform_point(
        const utils::Position2d& local_pt
    ) const noexcept;

    [[nodiscard]] utils::Position2d inverse_transform_point(
        const utils::Position2d& target_pt
    ) const noexcept;

    [[nodiscard]] utils::Covariance2d transform_covariance(
        const utils::Covariance2d& local_cov
    ) const noexcept;

    [[nodiscard]] Pose2d plus(const Eigen::Vector3d& delta) const noexcept;
};

// Constructs a circular-arc non-holonomic relative step $(\Delta x,\; \frac{1}{2}\Delta x\Delta\psi,\; \text{wrap}(\Delta\psi))$.
[[nodiscard]] Pose2d make_circular_arc_step(
    utils::Length dx,
    utils::Angle dpsi
) noexcept;

// Evaluates the planar circular-arc non-holonomic lateral defect $r = \Delta y - \frac{1}{2}\,\Delta x\,\Delta\psi$
// and optionally populates its local gradient $\frac{\partial r}{\partial (\Delta x, \Delta y, \Delta\psi)} = (-\frac{1}{2}\Delta\psi,\; 1,\; -\frac{1}{2}\Delta x)$.
[[nodiscard]] double planar_arc_lateral_defect(
    double dx_m,
    double dy_m,
    double dpsi_rad,
    Eigen::Vector3d* local_jacobian = nullptr
) noexcept;

// Composes $T_c = T_a \oplus T_b$ and populates the $3 \times 3$ analytical Jacobians.
[[nodiscard]] Pose2d compose_with_jacobians(
    const Pose2d& a,
    const Pose2d& b,
    Eigen::Matrix3d& jacobian_a,
    Eigen::Matrix3d& jacobian_b
) noexcept;

// Propagates a $3 \times 3$ pose covariance through SE(2) composition $T_c = T_a \oplus T_b$.
[[nodiscard]] Eigen::Matrix3d propagate_pose_covariance(
    const Pose2d& a,
    const Eigen::Matrix3d& cov_a,
    const Pose2d& b,
    const Eigen::Matrix3d& cov_b
) noexcept;

[[nodiscard]] WorldPoseCovariance3d propagate_pose_covariance(
    const Pose2d& a,
    const WorldPoseCovariance3d& cov_a,
    const Pose2d& b,
    const LocalPoseCovariance3d& cov_b
) noexcept;

// Transforms a 2D point $\mathbf{p}' = R(\psi)\,\mathbf{p} + \mathbf{t}$ and populates analytical Jacobians.
[[nodiscard]] utils::Position2d transform_point_with_jacobians(
    const Pose2d& pose,
    const utils::Position2d& local_pt,
    Eigen::Matrix<double, 2, 3>& jacobian_pose,
    Eigen::Matrix2d& jacobian_pt
) noexcept;

// Propagates a $3 \times 3$ world-frame pose covariance and $2 \times 2$ local point covariance into world coordinates.
[[nodiscard]] utils::Covariance2d propagate_point_covariance(
    const Pose2d& pose,
    const Eigen::Matrix3d& pose_cov,
    const utils::Position2d& local_pt,
    const utils::Covariance2d& local_cov
) noexcept;

[[nodiscard]] utils::Covariance2d propagate_point_covariance(
    const Pose2d& pose,
    const WorldPoseCovariance3d& pose_cov,
    const utils::Position2d& local_pt,
    const utils::Covariance2d& local_cov
) noexcept;

// Rotates a local vehicle-frame $3 \times 3$ pose covariance into the world frame.
[[nodiscard]] Eigen::Matrix3d rotate_pose_covariance_to_world(
    const Pose2d& world_from_vehicle,
    const Eigen::Matrix3d& local_pose_cov
) noexcept;

[[nodiscard]] WorldPoseCovariance3d rotate_pose_covariance_to_world(
    const Pose2d& world_from_vehicle,
    const LocalPoseCovariance3d& local_pose_cov
) noexcept;

} // namespace geometry

#pragma once

#include <optional>
#include <span>

#include <Eigen/Core>

#include "utils/quantities.hpp"

namespace geometry {

// Wraps an angle into the principal interval $(-\pi, \pi]$.
[[nodiscard]] utils::Angle wrap_angle(utils::Angle angle) noexcept;

// Planar rigid-body transformation $T \in \text{SE}(2)$ parameterized by translation $(x, y)$ and yaw $\psi$.
// When representing a vehicle pose in the world frame ($T_{w \leftarrow v}$), transform_point maps a
// vehicle-frame point $\mathbf{p}_v$ into world coordinates $\mathbf{p}_w = R(\psi)\,\mathbf{p}_v + \mathbf{t}$.
struct Pose2d {
    utils::Position2d translation{utils::pos2d(0.0, 0.0)};
    utils::Angle yaw{utils::angle(0.0)};

    // Returns the identity pose $(0, 0, 0)$.
    [[nodiscard]] static Pose2d identity() noexcept;

    // Extracts the X translation component.
    [[nodiscard]] utils::Length x() const noexcept {
        return utils::x(this->translation);
    }

    // Extracts the Y translation component.
    [[nodiscard]] utils::Length y() const noexcept {
        return utils::y(this->translation);
    }

    // Returns the 2x2 planar rotation matrix $R(\psi) = \begin{bmatrix} \cos\psi & -\sin\psi \\ \sin\psi & \cos\psi \end{bmatrix}$.
    [[nodiscard]] Eigen::Matrix2d rotation_matrix() const noexcept;

    // Returns the group inverse $T^{-1} = (-R(\psi)^\top \mathbf{t},\; \text{wrap}(-\psi))$.
    [[nodiscard]] Pose2d inverse() const noexcept;

    // Composes two SE(2) transforms: $T_a \oplus T_b = (R(\psi_a)\,\mathbf{t}_b + \mathbf{t}_a,\; \text{wrap}(\psi_a + \psi_b))$.
    [[nodiscard]] Pose2d compose(const Pose2d& rhs) const noexcept;

    // Operator alias for group composition $T_a \oplus T_b$.
    [[nodiscard]] Pose2d operator*(const Pose2d& rhs) const noexcept {
        return this->compose(rhs);
    }

    // Computes the relative transform $T_{\text{from}}^{-1} \oplus T_{\text{to}}$ expressing 'to' in the frame of 'from'.
    [[nodiscard]] static Pose2d between(const Pose2d& from, const Pose2d& to) noexcept;

    // Transforms a 2D point from the local frame into the target frame: $\mathbf{p}' = R(\psi)\,\mathbf{p} + \mathbf{t}$.
    [[nodiscard]] utils::Position2d transform_point(
        const utils::Position2d& local_pt
    ) const noexcept;

    // Transforms a 2D point from the target frame back into the local frame: $\mathbf{p} = R(\psi)^\top (\mathbf{p}' - \mathbf{t})$.
    [[nodiscard]] utils::Position2d inverse_transform_point(
        const utils::Position2d& target_pt
    ) const noexcept;

    // Rotates a 2x2 position covariance matrix into the target frame: $\Sigma' = R(\psi)\,\Sigma\,R(\psi)^\top$.
    [[nodiscard]] utils::Covariance2d transform_covariance(
        const utils::Covariance2d& local_cov
    ) const noexcept;

    // Applies an ambient parameter increment $\boldsymbol{\delta} = (\delta x, \delta y, \delta\psi)^\top$ with angle wrapping.
    [[nodiscard]] Pose2d plus(const Eigen::Vector3d& delta) const noexcept;
};

// Composes $T_c = T_a \oplus T_b$ and populates the $3 \times 3$ analytical Jacobians
// $J_a = \frac{\partial (T_a \oplus T_b)}{\partial T_a}$ and $J_b = \frac{\partial (T_a \oplus T_b)}{\partial T_b}$.
[[nodiscard]] Pose2d compose_with_jacobians(
    const Pose2d& a,
    const Pose2d& b,
    Eigen::Matrix3d& jacobian_a,
    Eigen::Matrix3d& jacobian_b
) noexcept;

// Propagates a $3 \times 3$ pose covariance through SE(2) composition $T_c = T_a \oplus T_b$:
// $$ \Sigma_c = J_a\, \Sigma_a\, J_a^\top + J_b\, \Sigma_b\, J_b^\top $$
[[nodiscard]] Eigen::Matrix3d propagate_pose_covariance(
    const Pose2d& a,
    const Eigen::Matrix3d& cov_a,
    const Pose2d& b,
    const Eigen::Matrix3d& cov_b
) noexcept;

// Transforms a 2D point $\mathbf{p}' = R(\psi)\,\mathbf{p} + \mathbf{t}$ and populates the analytical Jacobians
// $J_{\text{pose}} = \frac{\partial \mathbf{p}'}{\partial (x, y, \psi)} \in \mathbb{R}^{2 \times 3}$ and $J_{\text{pt}} = \frac{\partial \mathbf{p}'}{\partial \mathbf{p}} = R(\psi) \in \mathbb{R}^{2 \times 2}$.
[[nodiscard]] utils::Position2d transform_point_with_jacobians(
    const Pose2d& pose,
    const utils::Position2d& local_pt,
    Eigen::Matrix<double, 2, 3>& jacobian_pose,
    Eigen::Matrix2d& jacobian_pt
) noexcept;

// Propagates a $3 \times 3$ world-frame pose covariance and $2 \times 2$ local point covariance into a $2 \times 2$ target-frame point covariance:
// $$ \Sigma' = J_{\text{pose}}\, \Sigma_{\text{pose}}\, J_{\text{pose}}^\top + J_{\text{pt}}\, \Sigma_{\text{pt}}\, J_{\text{pt}}^\top $$
[[nodiscard]] utils::Covariance2d propagate_point_covariance(
    const Pose2d& pose,
    const Eigen::Matrix3d& pose_cov,
    const utils::Position2d& local_pt,
    const utils::Covariance2d& local_cov
) noexcept;

// Rotates a local vehicle-frame $3 \times 3$ pose covariance $(\Delta x_v, \Delta y_v, \Delta\psi)$ into the world frame
// $(\delta x_w, \delta y_w, \delta\psi_w)$ at world_from_vehicle:
// $$ J_{\text{rot}} = \begin{bmatrix} R(\psi_w) & \mathbf{0} \\ \mathbf{0}^\top & 1 \end{bmatrix}, \quad \Sigma_w = J_{\text{rot}}\, \Sigma_{\text{local}}\, J_{\text{rot}}^\top $$
[[nodiscard]] Eigen::Matrix3d rotate_pose_covariance_to_world(
    const Pose2d& world_from_vehicle,
    const Eigen::Matrix3d& local_pose_cov
) noexcept;

// Frame-tagged $3 \times 3$ $\mathrm{SE}(2)$ pose covariance wrapper providing unit-safe accessors
// for the $2 \times 2$ translational block ($\text{m}^2$) and rotational yaw variance ($\text{rad}^2$).
template <typename FrameTag>
struct PoseCovariance3d {
    Eigen::Matrix3d matrix{Eigen::Matrix3d::Zero()};

    constexpr PoseCovariance3d() noexcept = default;
    constexpr explicit PoseCovariance3d(const Eigen::Matrix3d& m) noexcept : matrix(m) {}

    [[nodiscard]] utils::Covariance2d translation_covariance() const noexcept {
        return utils::cov2d(this->matrix.topLeftCorner<2, 2>());
    }

    [[nodiscard]] utils::AngularVariance yaw_variance() const noexcept {
        return utils::angularVariance(this->matrix(2, 2));
    }
};

using LocalPoseCovariance3d = PoseCovariance3d<struct LocalVehicleFrameTag>;
using WorldPoseCovariance3d = PoseCovariance3d<struct WorldFrameTag>;

// Inverts a $2 \times 2$ symmetric positive-definite matrix with a diagonal regularization floor $\epsilon_{\min}$.
[[nodiscard]] Eigen::Matrix2d invert_2x2_spd(
    const Eigen::Matrix2d& mat,
    double min_diag = 1.0e-6
) noexcept;

// Computes the 2D Mahalanobis distance $d_M = \sqrt{\mathbf{r}^\top S^{-1} \mathbf{r}}$, or std::nullopt if $S$ is singular.
[[nodiscard]] std::optional<double> mahalanobis_distance_2d(
    const Eigen::Vector2d& residual_m,
    const Eigen::Matrix2d& cov_m2
) noexcept;

// Enforces a rotationally invariant cross-axis variance floor $\lambda_{\min} \ge \eta_{\text{cross}}\,\lambda_{\max}$
// and positional variance floor $\lambda \ge \sigma_{\min}^2$ in the $2 \times 2$ covariance eigenbasis.
[[nodiscard]] Eigen::Matrix2d condition_covariance_2d(
    const Eigen::Matrix2d& raw_cov_m2,
    utils::Length min_positional_sigma,
    double cross_axis_variance_fraction = 0.0
) noexcept;

// Decouples a vehicle-frame $2 \times 2$ ray-projected observation covariance into diagonal longitudinal and
// Schur-complement lateral bearing variances, stripping shared pitch-induced radial correlation:
// $$ \sigma_{y\mid x}^2 = \Sigma_{yy} - \frac{\Sigma_{xy}^2}{\Sigma_{xx}}, \qquad \Sigma_{\text{dec}} = \text{diag}\!\bigl(\Sigma_{xx} + \sigma_{x,\text{floor}}^2,\; \sigma_{y\mid x}^2 + \alpha_{\text{rad}}(\Sigma_{yy} - \sigma_{y\mid x}^2) + \sigma_{y,\text{floor}}^2\bigr) $$
[[nodiscard]] Eigen::Matrix2d decouple_vehicle_ray_covariance(
    const Eigen::Matrix2d& raw_cov_m2,
    utils::Length longitudinal_sigma_floor,
    utils::Length lateral_sigma_floor,
    double uncorrelated_radial_lateral_weight
) noexcept;

// Conditions a vehicle-frame $2 \times 2$ observation covariance in the orthonormal viewing-ray basis
// $\hat{\mathbf{u}} = (\mathbf{p}_v - \mathbf{o}_v) / \|\mathbf{p}_v - \mathbf{o}_v\|$, $\hat{\mathbf{n}} = (-u_y, u_x)^\top$
// so radial depth inflation never penalizes off-axis bearing residuals:
// $$ \Sigma_{\text{ray}} = \sigma_{r,\text{cond}}^2\,\hat{\mathbf{u}}\hat{\mathbf{u}}^\top + \sigma_{b,\text{cond}}^2\,\hat{\mathbf{n}}\hat{\mathbf{n}}^\top $$
[[nodiscard]] Eigen::Matrix2d condition_ray_covariance_2d(
    const Eigen::Matrix2d& raw_cov_m2,
    const utils::Position2d& vehicle_position,
    double radial_variance_scale,
    utils::Length radial_sigma_floor,
    utils::Length bearing_sigma_floor,
    double uncorrelated_radial_bearing_weight = 0.0,
    const utils::Position2d& ray_origin = utils::pos2d(0.0, 0.0)
) noexcept;

// Evaluates the planar circular-arc non-holonomic lateral defect $r = \Delta y - \frac{1}{2}\,\Delta x\,\Delta\psi$
// and optionally populates its local gradient $\frac{\partial r}{\partial (\Delta x, \Delta y, \Delta\psi)} = (-\frac{1}{2}\Delta\psi,\; 1,\; -\frac{1}{2}\Delta x)$.
[[nodiscard]] double planar_arc_lateral_defect(
    double dx_m,
    double dy_m,
    double dpsi_rad,
    Eigen::Vector3d* local_jacobian = nullptr
) noexcept;

// Computes the spatial RMS spread $s = \sqrt{\frac{1}{N} \sum_i \|\mathbf{p}_i - \bar{\mathbf{p}}\|_2^2}$ of a 2D point set in meters.
[[nodiscard]] utils::Length compute_rms_point_spread(
    std::span<const Eigen::Vector2d> points_m
) noexcept;

// Explicit 3D rigid transform $T_{\text{veh}\leftarrow\text{cam}} \in \text{SE}(3)$ between the OpenCV optical
// camera frame ($\mathcal{F}_c$: $+X_c$ right, $+Y_c$ down, $+Z_c$ forward) and the ISO 8855 vehicle frame
// ($\mathcal{F}_v$: $+X_v$ forward, $+Y_v$ left, $+Z_v$ up, origin on ground below rear axle).
class CameraToVehicleTransform {
public:
    // Constructs the zero-mount, zero-orientation transform ($R_{\text{veh}\leftarrow\text{cam}} = R_{\text{base}}$).
    CameraToVehicleTransform() noexcept;

    // Constructs the SE(3) transform from camera mount translation and roll/pitch/yaw angles in the vehicle frame:
    // $$ R_{\text{veh}\leftarrow\text{cam}} = R_z(\psi)\, R_y(\theta)\, R_x(\phi)\, R_{\text{base}}, \quad R_{\text{base}} = \begin{bmatrix} 0 & 0 & 1 \\ -1 & 0 & 0 \\ 0 & -1 & 0 \end{bmatrix} $$
    CameraToVehicleTransform(
        const utils::Position3d& mount_position,
        utils::Angle roll,
        utils::Angle pitch,
        utils::Angle yaw
    );

    // Transforms a 3D point from the camera optical frame $\mathcal{F}_c$ to the vehicle frame $\mathcal{F}_v$.
    [[nodiscard]] utils::Position3d camera_to_vehicle_point(
        const utils::Position3d& point_cam
    ) const noexcept;

    // Transforms a 3D point from the vehicle frame $\mathcal{F}_v$ to the camera optical frame $\mathcal{F}_c$.
    [[nodiscard]] utils::Position3d vehicle_to_camera_point(
        const utils::Position3d& point_veh
    ) const noexcept;

    // Rotates a 3D direction ray from the camera optical frame $\mathcal{F}_c$ to the vehicle frame $\mathcal{F}_v$.
    [[nodiscard]] Eigen::Vector3d camera_to_vehicle_ray(
        const Eigen::Vector3d& ray_cam
    ) const noexcept;

    // Rotates a 3D direction ray from the vehicle frame $\mathcal{F}_v$ to the camera optical frame $\mathcal{F}_c$.
    [[nodiscard]] Eigen::Vector3d vehicle_to_camera_ray(
        const Eigen::Vector3d& ray_veh
    ) const noexcept;

    // Returns the camera optical center position in the vehicle frame $\mathcal{F}_v$.
    [[nodiscard]] const utils::Position3d& mount_position() const noexcept {
        return this->mount_pos_veh;
    }

    // Returns the $3 \times 3$ rotation matrix $R_{\text{veh}\leftarrow\text{cam}}$.
    [[nodiscard]] const Eigen::Matrix3d& rotation_veh_from_cam() const noexcept {
        return this->r_veh_from_cam;
    }

private:
    utils::Position3d mount_pos_veh{utils::pos3d(0.0, 0.0, 0.0)};
    Eigen::Matrix3d r_veh_from_cam{Eigen::Matrix3d::Identity()};
};

} // namespace geometry

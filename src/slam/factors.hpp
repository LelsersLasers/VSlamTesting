#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>

#include <Eigen/Core>

#include "geometry/frames.hpp"
#include "slam/factor.hpp"
#include "slam/robust_loss.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace slam {

// Computes symmetric positive-definite square-root information $L$ ($L^\top L = \Sigma^{-1}$) from a $2 \times 2$ covariance matrix.
[[nodiscard]] Eigen::Matrix2d sqrt_information_from_covariance_2d(
    const Eigen::Matrix2d& covariance,
    double min_variance = 1.0e-12
) noexcept;

// Computes symmetric positive-definite square-root information $L$ ($L^\top L = \Lambda$) from a $2 \times 2$ information matrix.
[[nodiscard]] Eigen::Matrix2d sqrt_information_from_information_2d(
    const Eigen::Matrix2d& information,
    double min_info = 1.0e-12
) noexcept;

// Computes symmetric positive-definite square-root information $L$ ($L^\top L = \Sigma^{-1}$) from a $3 \times 3$ covariance matrix.
[[nodiscard]] Eigen::Matrix3d sqrt_information_from_covariance_3d(
    const Eigen::Matrix3d& covariance,
    double min_variance = 1.0e-12
) noexcept;

// Computes symmetric positive-definite square-root information $L$ ($L^\top L = \Lambda$) from a $3 \times 3$ information matrix.
[[nodiscard]] Eigen::Matrix3d sqrt_information_from_information_3d(
    const Eigen::Matrix3d& information,
    double min_info = 1.0e-12
) noexcept;

// Unary SE(2) pose prior factor removing global gauge freedom:
// $$ \mathbf{e}(T) = L \begin{bmatrix} \mathbf{t} - \bar{\mathbf{t}} \\ \text{wrap}(\psi - \bar{\psi}) \end{bmatrix} $$
class PosePriorFactor final : public Factor {
public:
    PosePriorFactor(
        utils::VariableId pose_id,
        const geometry::Pose2d& prior_pose,
        const Eigen::Matrix3d& covariance,
        std::shared_ptr<const RobustLoss> loss = nullptr
    ) noexcept;

    [[nodiscard]] static PosePriorFactor from_information(
        utils::VariableId pose_id,
        const geometry::Pose2d& prior_pose,
        const Eigen::Matrix3d& information,
        std::shared_ptr<const RobustLoss> loss = nullptr
    ) noexcept;

    [[nodiscard]] std::span<const utils::VariableId> variables() const noexcept override {
        return this->vars_;
    }

    [[nodiscard]] int32_t residual_dim() const noexcept override {
        return 3;
    }

    [[nodiscard]] const RobustLoss* robust_loss() const noexcept override {
        return this->loss_.get();
    }

    void evaluate(
        const State& state,
        Eigen::VectorXd& residual,
        JacobianBlocks& jacobians
    ) const override;

    [[nodiscard]] const geometry::Pose2d& prior_pose() const noexcept {
        return this->prior_pose_;
    }

    [[nodiscard]] const Eigen::Matrix3d& sqrt_information() const noexcept {
        return this->sqrt_info_;
    }

private:
    struct SqrtInfoTag {};

    PosePriorFactor(
        SqrtInfoTag,
        utils::VariableId pose_id,
        const geometry::Pose2d& prior_pose,
        const Eigen::Matrix3d& sqrt_info,
        std::shared_ptr<const RobustLoss> loss
    ) noexcept;

    std::array<utils::VariableId, 1> vars_{};
    geometry::Pose2d prior_pose_{geometry::Pose2d::identity()};
    Eigen::Matrix3d sqrt_info_{Eigen::Matrix3d::Identity()};
    std::shared_ptr<const RobustLoss> loss_{};
};

// Binary SE(2)-pose-to-2D-landmark local cone observation factor:
// $$ \mathbf{e}(T_i, \mathbf{l}_j) = L_{ij} \bigl(R(\psi_i)^\top (\mathbf{l}_j - \mathbf{t}_i) - \mathbf{z}_{ij}\bigr) $$
class ConeObservationFactor final : public Factor {
public:
    ConeObservationFactor(
        utils::VariableId pose_id,
        utils::VariableId landmark_id,
        const utils::Position2d& measured_local_position,
        const Eigen::Matrix2d& covariance,
        std::shared_ptr<const RobustLoss> loss = nullptr
    ) noexcept;

    [[nodiscard]] static ConeObservationFactor from_information(
        utils::VariableId pose_id,
        utils::VariableId landmark_id,
        const utils::Position2d& measured_local_position,
        const Eigen::Matrix2d& information,
        std::shared_ptr<const RobustLoss> loss = nullptr
    ) noexcept;

    [[nodiscard]] std::span<const utils::VariableId> variables() const noexcept override {
        return this->vars_;
    }

    [[nodiscard]] int32_t residual_dim() const noexcept override {
        return 2;
    }

    [[nodiscard]] const RobustLoss* robust_loss() const noexcept override {
        return this->loss_.get();
    }

    void evaluate(
        const State& state,
        Eigen::VectorXd& residual,
        JacobianBlocks& jacobians
    ) const override;

    [[nodiscard]] const utils::Position2d& measured_local_position() const noexcept {
        return this->measured_local_pos_;
    }

    [[nodiscard]] const Eigen::Matrix2d& sqrt_information() const noexcept {
        return this->sqrt_info_;
    }

private:
    struct SqrtInfoTag {};

    ConeObservationFactor(
        SqrtInfoTag,
        utils::VariableId pose_id,
        utils::VariableId landmark_id,
        const utils::Position2d& measured_local_position,
        const Eigen::Matrix2d& sqrt_info,
        std::shared_ptr<const RobustLoss> loss
    ) noexcept;

    std::array<utils::VariableId, 2> vars_{};
    utils::Position2d measured_local_pos_{utils::pos2d(0.0, 0.0)};
    Eigen::Matrix2d sqrt_info_{Eigen::Matrix2d::Identity()};
    std::shared_ptr<const RobustLoss> loss_{};
};

// Binary SE(2) relative-pose factor between two vehicle poses:
// $$ \mathbf{e}(T_i, T_j) = L_{ij} \begin{bmatrix} R(\psi_i)^\top (\mathbf{t}_j - \mathbf{t}_i) - \Delta\bar{\mathbf{t}} \\ \text{wrap}\bigl((\psi_j - \psi_i) - \Delta\bar{\psi}\bigr) \end{bmatrix} $$
class RelativePoseFactor final : public Factor {
public:
    RelativePoseFactor(
        utils::VariableId from_pose_id,
        utils::VariableId to_pose_id,
        const geometry::Pose2d& measured_relative_pose,
        const Eigen::Matrix3d& covariance,
        std::shared_ptr<const RobustLoss> loss = nullptr
    ) noexcept;

    [[nodiscard]] static RelativePoseFactor from_information(
        utils::VariableId from_pose_id,
        utils::VariableId to_pose_id,
        const geometry::Pose2d& measured_relative_pose,
        const Eigen::Matrix3d& information,
        std::shared_ptr<const RobustLoss> loss = nullptr
    ) noexcept;

    [[nodiscard]] std::span<const utils::VariableId> variables() const noexcept override {
        return this->vars_;
    }

    [[nodiscard]] int32_t residual_dim() const noexcept override {
        return 3;
    }

    [[nodiscard]] const RobustLoss* robust_loss() const noexcept override {
        return this->loss_.get();
    }

    void evaluate(
        const State& state,
        Eigen::VectorXd& residual,
        JacobianBlocks& jacobians
    ) const override;

    [[nodiscard]] const geometry::Pose2d& measured_relative_pose() const noexcept {
        return this->measured_rel_pose_;
    }

    [[nodiscard]] const Eigen::Matrix3d& sqrt_information() const noexcept {
        return this->sqrt_info_;
    }

private:
    struct SqrtInfoTag {};

    RelativePoseFactor(
        SqrtInfoTag,
        utils::VariableId from_pose_id,
        utils::VariableId to_pose_id,
        const geometry::Pose2d& measured_relative_pose,
        const Eigen::Matrix3d& sqrt_info,
        std::shared_ptr<const RobustLoss> loss
    ) noexcept;

    std::array<utils::VariableId, 2> vars_{};
    geometry::Pose2d measured_rel_pose_{geometry::Pose2d::identity()};
    Eigen::Matrix3d sqrt_info_{Eigen::Matrix3d::Identity()};
    std::shared_ptr<const RobustLoss> loss_{};
};

// Planar circular-arc tangent constraint between consecutive poses $(T_i, T_j)$:
// $$ e_{\text{arc}}(T_i, T_j) = \frac{1}{\sigma_{\text{arc}}} \left( \Delta y_{ij} - \frac{1}{2}\,\Delta x_{ij}\,\Delta\psi_{ij} \right) $$
// Eliminates the forward-camera lateral-crabbing vs yaw nullspace without using external sensors or cone measurements.
class PlanarArcMotionFactor final : public Factor {
public:
    PlanarArcMotionFactor(
        utils::VariableId from_pose_id,
        utils::VariableId to_pose_id,
        utils::Length lateral_sigma,
        std::shared_ptr<const RobustLoss> loss = nullptr
    ) noexcept;

    [[nodiscard]] std::span<const utils::VariableId> variables() const noexcept override {
        return this->vars_;
    }

    [[nodiscard]] int32_t residual_dim() const noexcept override {
        return 1;
    }

    [[nodiscard]] const RobustLoss* robust_loss() const noexcept override {
        return this->loss_.get();
    }

    void evaluate(
        const State& state,
        Eigen::VectorXd& residual,
        JacobianBlocks& jacobians
    ) const override;

private:
    std::array<utils::VariableId, 2> vars_{};
    double inv_sigma_{1.0};
    std::shared_ptr<const RobustLoss> loss_{};
};

// Ternary constant-velocity smoothness factor across three consecutive poses $(T_i, T_j, T_k)$:
// $$ \mathbf{e}_{\text{cv}}(T_i, T_j, T_k) = \begin{bmatrix} (\Delta x_{jk} - \Delta x_{ij}) / \sigma_{\Delta v_x} \\ \text{wrap}(\Delta\psi_{jk} - \Delta\psi_{ij}) / \sigma_{\Delta\omega} \end{bmatrix} $$
// Regularizes unphysical frame-to-frame longitudinal/yaw acceleration spikes when close-range cones exit the FOV,
// while leaving constant-speed scale and constant-curvature yaw rate completely unconstrained (zero cone double-counting).
class ConstantVelocityMotionFactor final : public Factor {
public:
    ConstantVelocityMotionFactor(
        utils::VariableId prev_pose_id,
        utils::VariableId curr_pose_id,
        utils::VariableId next_pose_id,
        utils::Length longitudinal_accel_sigma,
        utils::Angle yaw_accel_sigma,
        std::shared_ptr<const RobustLoss> loss = nullptr
    ) noexcept;

    [[nodiscard]] std::span<const utils::VariableId> variables() const noexcept override {
        return this->vars_;
    }

    [[nodiscard]] int32_t residual_dim() const noexcept override {
        return 2;
    }

    [[nodiscard]] const RobustLoss* robust_loss() const noexcept override {
        return this->loss_.get();
    }

    void evaluate(
        const State& state,
        Eigen::VectorXd& residual,
        JacobianBlocks& jacobians
    ) const override;

private:
    std::array<utils::VariableId, 3> vars_{};
    double inv_lon_sigma_{1.0};
    double inv_yaw_sigma_{1.0};
    std::shared_ptr<const RobustLoss> loss_{};
};

} // namespace slam

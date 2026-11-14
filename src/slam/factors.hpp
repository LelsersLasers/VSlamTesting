#pragma once

#include <cstdint>
#include <memory>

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
class PosePriorFactor final : public SizedFactor<3, 1> {
public:
    using Factor::evaluate;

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

    void evaluate(
        const State& state,
        Eigen::VectorXd& residual,
        JacobianBlocks* jacobians = nullptr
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

    geometry::Pose2d prior_pose_{geometry::Pose2d::identity()};
    Eigen::Matrix3d sqrt_info_{Eigen::Matrix3d::Identity()};
};

// Unary 2D landmark position prior factor anchoring a previously converged landmark:
// $$ \mathbf{e}(\mathbf{l}) = L (\mathbf{l} - \bar{\mathbf{l}}) $$
class LandmarkPriorFactor final : public SizedFactor<2, 1> {
public:
    using Factor::evaluate;

    LandmarkPriorFactor(
        utils::VariableId landmark_id,
        const utils::Position2d& prior_position,
        const Eigen::Matrix2d& covariance,
        std::shared_ptr<const RobustLoss> loss = nullptr
    ) noexcept;

    [[nodiscard]] static LandmarkPriorFactor from_information(
        utils::VariableId landmark_id,
        const utils::Position2d& prior_position,
        const Eigen::Matrix2d& information,
        std::shared_ptr<const RobustLoss> loss = nullptr
    ) noexcept;

    void evaluate(
        const State& state,
        Eigen::VectorXd& residual,
        JacobianBlocks* jacobians = nullptr
    ) const override;

    [[nodiscard]] const utils::Position2d& prior_position() const noexcept {
        return this->prior_pos_;
    }

    [[nodiscard]] const Eigen::Matrix2d& sqrt_information() const noexcept {
        return this->sqrt_info_;
    }

private:
    struct SqrtInfoTag {};

    LandmarkPriorFactor(
        SqrtInfoTag,
        utils::VariableId landmark_id,
        const utils::Position2d& prior_position,
        const Eigen::Matrix2d& sqrt_info,
        std::shared_ptr<const RobustLoss> loss
    ) noexcept;

    utils::Position2d prior_pos_{utils::pos2d(0.0, 0.0)};
    Eigen::Matrix2d sqrt_info_{Eigen::Matrix2d::Identity()};
};

// Binary SE(2)-pose-to-2D-landmark local cone observation factor:
// $$ \mathbf{e}(T_i, \mathbf{l}_j) = L_{ij} \bigl(R(\psi_i)^\top (\mathbf{l}_j - \mathbf{t}_i) - \mathbf{z}_{ij}\bigr) $$
class ConeObservationFactor final : public SizedFactor<2, 2> {
public:
    using Factor::evaluate;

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

    void evaluate(
        const State& state,
        Eigen::VectorXd& residual,
        JacobianBlocks* jacobians = nullptr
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

    utils::Position2d measured_local_pos_{utils::pos2d(0.0, 0.0)};
    Eigen::Matrix2d sqrt_info_{Eigen::Matrix2d::Identity()};
};

// Binary SE(2) relative-pose factor between two vehicle poses:
// $$ \mathbf{e}(T_i, T_j) = L_{ij} \begin{bmatrix} R(\psi_i)^\top (\mathbf{t}_j - \mathbf{t}_i) - \Delta\bar{\mathbf{t}} \\ \text{wrap}\bigl((\psi_j - \psi_i) - \Delta\bar{\psi}\bigr) \end{bmatrix} $$
class RelativePoseFactor final : public SizedFactor<3, 2> {
public:
    using Factor::evaluate;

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

    void evaluate(
        const State& state,
        Eigen::VectorXd& residual,
        JacobianBlocks* jacobians = nullptr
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

    geometry::Pose2d measured_rel_pose_{geometry::Pose2d::identity()};
    Eigen::Matrix3d sqrt_info_{Eigen::Matrix3d::Identity()};
};

// Planar circular-arc tangent constraint between consecutive poses $(T_i, T_j)$:
// $$ e_{\text{arc}}(T_i, T_j) = \frac{1}{\sigma_{\text{arc}}} \left( \Delta y_{ij} - \frac{1}{2}\,\Delta x_{ij}\,\Delta\psi_{ij} \right) $$
class PlanarArcMotionFactor final : public SizedFactor<1, 2> {
public:
    using Factor::evaluate;

    PlanarArcMotionFactor(
        utils::VariableId from_pose_id,
        utils::VariableId to_pose_id,
        utils::Length lateral_sigma,
        std::shared_ptr<const RobustLoss> loss = nullptr
    ) noexcept;

    void evaluate(
        const State& state,
        Eigen::VectorXd& residual,
        JacobianBlocks* jacobians = nullptr
    ) const override;

private:
    double inv_sigma_{1.0};
};

// Ternary constant-velocity smoothness factor across three consecutive poses $(T_i, T_j, T_k)$ with time steps $(\Delta t_{ij}, \Delta t_{jk})$:
// $$ \mathbf{e}_{\text{cv}}(T_i, T_j, T_k) = \begin{bmatrix} \bigl(w_{jk}\Delta x_{jk} - w_{ij}\Delta x_{ij}\bigr) / \sigma_{\Delta x} \\ \bigl(w_{jk}\Delta\psi_{jk} - w_{ij}\Delta\psi_{ij}\bigr) / \sigma_{\Delta\psi} \end{bmatrix}, \quad w_{ij} = \frac{\bar{\Delta t}}{\Delta t_{ij}}, \; w_{jk} = \frac{\bar{\Delta t}}{\Delta t_{jk}} $$
class ConstantVelocityMotionFactor final : public SizedFactor<2, 3> {
public:
    using Factor::evaluate;

    ConstantVelocityMotionFactor(
        utils::VariableId prev_pose_id,
        utils::VariableId curr_pose_id,
        utils::VariableId next_pose_id,
        utils::Duration dt_prev,
        utils::Duration dt_curr,
        utils::Length longitudinal_step_sigma,
        utils::Angle yaw_step_sigma,
        std::shared_ptr<const RobustLoss> loss = nullptr
    ) noexcept;

    // Equal-time-step convenience constructor ($w_{ij} = w_{jk} = 1$).
    ConstantVelocityMotionFactor(
        utils::VariableId prev_pose_id,
        utils::VariableId curr_pose_id,
        utils::VariableId next_pose_id,
        utils::Length longitudinal_step_sigma,
        utils::Angle yaw_step_sigma,
        std::shared_ptr<const RobustLoss> loss = nullptr
    ) noexcept;

    void evaluate(
        const State& state,
        Eigen::VectorXd& residual,
        JacobianBlocks* jacobians = nullptr
    ) const override;

private:
    double weight_prev_{1.0};
    double weight_curr_{1.0};
    double inv_lon_sigma_{1.0};
    double inv_yaw_sigma_{1.0};
};

} // namespace slam

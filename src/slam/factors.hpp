#pragma once

#include <memory>

#include <Eigen/Core>

#include "geometry/se2.hpp"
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

// Computes symmetric positive-definite square-root information $L$ ($L^\top L = \Sigma^{-1}$) from a $3 \times 3$ covariance matrix.
[[nodiscard]] Eigen::Matrix3d sqrt_information_from_covariance_3d(
    const Eigen::Matrix3d& covariance,
    double min_variance = 1.0e-12
) noexcept;

// Relative SE(2) displacement $(\Delta x, \Delta y, \Delta\psi)$ of `pose_to` in `pose_from`'s local frame
// together with its exact $3 \times 3$ analytical Jacobians w.r.t. `(pose_from, pose_to)`.
struct RelativeSe2Kinematics {
    Eigen::Vector3d local_delta{Eigen::Vector3d::Zero()};
    Eigen::Matrix3d j_from{Eigen::Matrix3d::Zero()};
    Eigen::Matrix3d j_to{Eigen::Matrix3d::Zero()};
};

// Computes `pose_from.inverse() * pose_to` in local coordinates and optionally its analytical Jacobians.
[[nodiscard]] RelativeSe2Kinematics evaluate_relative_se2_kinematics(
    const geometry::Pose2d& pose_from,
    const geometry::Pose2d& pose_to,
    bool compute_jacobians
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
    utils::Position2d prior_pos_{utils::pos2d(0.0, 0.0)};
    Eigen::Matrix2d sqrt_info_{Eigen::Matrix2d::Identity()};
};

// Binary SE(2)-pose-to-2D-landmark local observation factor:
// $$ \mathbf{e}(T_i, \mathbf{l}_j) = L_{ij} \bigl(R(\psi_i)^\top (\mathbf{l}_j - \mathbf{t}_i) - \mathbf{z}_{ij}\bigr) $$
class Pose2dPoint2dFactor final : public SizedFactor<2, 2> {
public:
    using Factor::evaluate;

    Pose2dPoint2dFactor(
        utils::VariableId pose_id,
        utils::VariableId landmark_id,
        const utils::Position2d& measured_local_position,
        const Eigen::Matrix2d& covariance,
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
    utils::Position2d measured_local_pos_{utils::pos2d(0.0, 0.0)};
    Eigen::Matrix2d sqrt_info_{Eigen::Matrix2d::Identity()};
};

using ConeObservationFactor = Pose2dPoint2dFactor;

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
    geometry::Pose2d measured_rel_pose_{geometry::Pose2d::identity()};
    Eigen::Matrix3d sqrt_info_{Eigen::Matrix3d::Identity()};
};

} // namespace slam

#include "slam/motion_factors.hpp"

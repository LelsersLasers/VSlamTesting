#pragma once

#include <memory>

#include <Eigen/Core>

#include "slam/factor.hpp"
#include "slam/robust_loss.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace slam {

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

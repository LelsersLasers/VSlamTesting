#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include <Eigen/Core>

#include "slam/robust_loss.hpp"
#include "slam/state.hpp"
#include "utils/ids.hpp"

namespace slam {

// Analytical Jacobian matrix $\frac{\partial \mathbf{e}}{\partial \boldsymbol{\delta}_j}$ for one connected variable.
struct JacobianBlock {
    utils::VariableId variable_id{};
    Eigen::MatrixXd matrix{};
};

using JacobianBlocks = std::vector<JacobianBlock>;

// Generic measurement factor interface returning whitened residuals and per-variable Jacobian blocks.
class Factor {
public:
    virtual ~Factor() = default;

    // Ordered list of optimization variables connected by this factor.
    [[nodiscard]] virtual std::span<const utils::VariableId> variables() const noexcept = 0;

    // Dimension of the whitened residual vector $\mathbf{e}(\mathbf{x})$.
    [[nodiscard]] virtual int32_t residual_dim() const noexcept = 0;

    // Optional robust M-estimator loss applied to $\|\mathbf{e}(\mathbf{x})\|_2^2$ (nullptr implies L2 loss).
    [[nodiscard]] virtual const RobustLoss* robust_loss() const noexcept {
        return nullptr;
    }

    // Evaluates the whitened residual vector $\mathbf{e}(\mathbf{x})$ and analytical Jacobian blocks $J_j$.
    virtual void evaluate(
        const State& state,
        Eigen::VectorXd& residual,
        JacobianBlocks& jacobians
    ) const = 0;
};

} // namespace slam

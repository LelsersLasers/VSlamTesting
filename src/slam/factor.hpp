#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "slam/robust_loss.hpp"
#include "slam/state.hpp"
#include "utils/ids.hpp"

namespace slam {

// Inline-buffered Jacobian matrix avoiding heap allocation for all variable blocks up to 6D (e.g., SE(3)).
using JacobianMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 6, 6>;

// Analytical Jacobian matrix $\frac{\partial \mathbf{e}}{\partial \boldsymbol{\delta}_j}$ for one connected variable.
struct JacobianBlock {
    utils::VariableId variable_id{};
    JacobianMatrix matrix{};
};

using JacobianBlocks = std::vector<JacobianBlock>;

// Generic measurement factor interface returning whitened residuals and optional per-variable Jacobian blocks.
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

    // Evaluates the whitened residual vector $\mathbf{e}(\mathbf{x})$, and populates analytical Jacobian blocks
    // when jacobians != nullptr (pass nullptr during cost-only evaluations).
    virtual void evaluate(
        const State& state,
        Eigen::VectorXd& residual,
        JacobianBlocks* jacobians = nullptr
    ) const = 0;

    // Convenience overload populating a non-null JacobianBlocks reference.
    void evaluate(
        const State& state,
        Eigen::VectorXd& residual,
        JacobianBlocks& jacobians
    ) const {
        this->evaluate(state, residual, &jacobians);
    }
};

// Fixed-arity, fixed-residual-dimension helper base eliminating boilerplate across concrete factors.
template <int32_t ResidualDim, size_t Arity>
class SizedFactor : public Factor {
public:
    [[nodiscard]] std::span<const utils::VariableId> variables() const noexcept final {
        return this->vars_;
    }

    [[nodiscard]] int32_t residual_dim() const noexcept final {
        return ResidualDim;
    }

    [[nodiscard]] const RobustLoss* robust_loss() const noexcept final {
        return this->loss_.get();
    }

protected:
    explicit SizedFactor(
        std::array<utils::VariableId, Arity> vars,
        std::shared_ptr<const RobustLoss> loss = nullptr
    ) noexcept
        : vars_(vars),
          loss_(std::move(loss)) {}

    [[nodiscard]] const std::array<utils::VariableId, Arity>& var_ids() const noexcept {
        return this->vars_;
    }

private:
    std::array<utils::VariableId, Arity> vars_{};
    std::shared_ptr<const RobustLoss> loss_{};
};

} // namespace slam

#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <unordered_map>

#include <Eigen/Core>

#include "slam/factor_graph.hpp"
#include "slam/state.hpp"
#include "utils/ids.hpp"

namespace slam {

// Stores exact per-variable marginal covariance blocks $\Sigma_{vv} = (H^{-1})_{vv}$ extracted from the SLAM Hessian.
class MarginalCovariances {
public:
    MarginalCovariances() = default;

    void insert(utils::VariableId id, Eigen::MatrixXd covariance_block);

    [[nodiscard]] bool contains(utils::VariableId id) const noexcept {
        return this->blocks_.contains(id);
    }

    [[nodiscard]] size_t size() const noexcept {
        return this->blocks_.size();
    }

    [[nodiscard]] const Eigen::MatrixXd* find_block(utils::VariableId id) const noexcept;

    [[nodiscard]] std::optional<Eigen::Matrix3d> pose_covariance(
        utils::VariableId id
    ) const noexcept;

    [[nodiscard]] std::optional<Eigen::Matrix2d> landmark_covariance(
        utils::VariableId id
    ) const noexcept;

private:
    std::unordered_map<utils::VariableId, Eigen::MatrixXd> blocks_{};
};

// Computes exact per-variable marginal covariance blocks $(H^{-1})_{vv}$ from a pre-assembled LinearizedSystem
// using sparse SimplicialLDLT ($P H P^\top = L D L^\top$) and Takahashi's selected-inverse recurrence.
// When target_variables is empty, extracts blocks for all variables in sys.layout; otherwise extracts only target_variables.
[[nodiscard]] std::optional<MarginalCovariances> compute_marginal_covariances(
    LinearizedSystem sys,
    double diagonal_regularization = 1.0e-9,
    std::span<const utils::VariableId> target_variables = {}
);

// Assembles the linearized normal equations at state and extracts exact per-variable marginal covariance blocks.
[[nodiscard]] std::optional<MarginalCovariances> compute_marginal_covariances(
    const FactorGraph& graph,
    const State& state,
    double diagonal_regularization = 1.0e-9,
    std::span<const utils::VariableId> target_variables = {}
);

} // namespace slam

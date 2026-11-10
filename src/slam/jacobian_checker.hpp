#pragma once

#include <vector>

#include <Eigen/Core>

#include "slam/factor.hpp"
#include "slam/state.hpp"
#include "utils/ids.hpp"

namespace slam {

// Analytical vs. central finite-difference Jacobian comparison for one connected variable block.
struct VariableJacobianDiff {
    utils::VariableId variable_id{};
    Eigen::MatrixXd analytical{};
    Eigen::MatrixXd numerical{};
    double max_abs_error{0.0};
};

// Aggregate finite-difference verification result across all variables of a Factor.
struct JacobianCheckResult {
    bool passed{true};
    double max_abs_error{0.0};
    std::vector<VariableJacobianDiff> blocks{};
};

// Compares a Factor's analytical JacobianBlocks against central finite differences on the manifold:
// $$ J_{\text{num}}(:, m) = \frac{\mathbf{e}(\mathbf{x}_j \boxplus \epsilon\mathbf{e}_m) - \mathbf{e}(\mathbf{x}_j \boxminus \epsilon\mathbf{e}_m)}{2\epsilon} $$
[[nodiscard]] JacobianCheckResult check_factor_jacobians(
    const Factor& factor,
    const State& state,
    double step_size = 1.0e-6,
    double max_abs_tolerance = 1.0e-6
);

} // namespace slam

#include "slam/jacobian_checker.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace slam {

JacobianCheckResult check_factor_jacobians(
    const Factor& factor,
    const State& state,
    double step_size,
    double max_abs_tolerance
) {
    Eigen::VectorXd base_residual;
    JacobianBlocks analytical_blocks;
    factor.evaluate(state, base_residual, &analytical_blocks);

    JacobianCheckResult result;
    const auto connected_vars = factor.variables();
    if (analytical_blocks.size() != connected_vars.size() ||
        base_residual.size() != static_cast<Eigen::Index>(factor.residual_dim())) {
        result.passed = false;
        return result;
    }

    result.blocks.reserve(connected_vars.size());

    for (size_t i = 0; i < connected_vars.size(); ++i) {
        const utils::VariableId var_id = connected_vars[i];
        const Eigen::MatrixXd j_analytical(analytical_blocks[i].matrix);
        const int32_t tangent_dim = state.tangent_dim(var_id);
        const auto rows = static_cast<Eigen::Index>(factor.residual_dim());
        const auto cols = static_cast<Eigen::Index>(tangent_dim);

        if (analytical_blocks[i].variable_id != var_id ||
            j_analytical.rows() != rows ||
            j_analytical.cols() != cols) {
            result.passed = false;
            return result;
        }

        Eigen::MatrixXd j_numerical(rows, cols);
        Eigen::VectorXd res_plus;
        Eigen::VectorXd res_minus;
        State perturbed_state;
        for (Eigen::Index col = 0; col < cols; ++col) {
            perturbed_state.copy_from(state);
            Eigen::VectorXd delta_plus = Eigen::VectorXd::Zero(cols);
            delta_plus(col) = step_size;
            perturbed_state.apply_increment(var_id, delta_plus);
            factor.evaluate(perturbed_state, res_plus, nullptr);

            perturbed_state.copy_from(state);
            Eigen::VectorXd delta_minus = Eigen::VectorXd::Zero(cols);
            delta_minus(col) = -step_size;
            perturbed_state.apply_increment(var_id, delta_minus);
            factor.evaluate(perturbed_state, res_minus, nullptr);

            j_numerical.col(col) = (res_plus - res_minus) / (2.0 * step_size);
        }

        const double block_err = (j_analytical - j_numerical).cwiseAbs().maxCoeff();
        result.max_abs_error = std::max(result.max_abs_error, block_err);
        if (!std::isfinite(block_err) || block_err > max_abs_tolerance) {
            result.passed = false;
        }

        result.blocks.push_back(VariableJacobianDiff{
            .variable_id = var_id,
            .analytical = j_analytical,
            .numerical = j_numerical,
            .max_abs_error = block_err
        });
    }

    return result;
}

} // namespace slam

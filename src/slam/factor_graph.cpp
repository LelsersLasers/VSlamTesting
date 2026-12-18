#include "slam/factor_graph.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace slam {

void FactorGraph::add_factor(std::unique_ptr<Factor> factor) {
    if (factor == nullptr) {
        throw std::invalid_argument("Cannot add null Factor to FactorGraph");
    }
    this->factors_.push_back(std::move(factor));
}

Eigen::Index FactorGraph::total_residual_dim() const noexcept {
    Eigen::Index total = 0;
    for (const auto& factor : this->factors_) {
        total += static_cast<Eigen::Index>(factor->residual_dim());
    }
    return total;
}

double FactorGraph::evaluate_cost(const State& state) const {
    double total_cost = 0.0;
    Eigen::VectorXd residual;

    for (const auto& factor : this->factors_) {
        factor->evaluate(state, residual, nullptr);
        const double sq_norm = residual.squaredNorm();
        if (const RobustLoss* loss = factor->robust_loss(); loss != nullptr) {
            total_cost += 0.5 * loss->evaluate(sq_norm).rho;
        } else {
            total_cost += 0.5 * sq_norm;
        }
    }

    return total_cost;
}

LinearizationLayout build_linearization_layout(const State& state) {
    LinearizationLayout layout;
    layout.entries.reserve(state.size());

    Eigen::Index offset = 0;
    for (const State::VariableEntry& entry : state.entries()) {
        const int32_t dim = entry.tangent_dim();
        layout.entries.push_back(VariableLayoutEntry{
            .variable_id = entry.id,
            .col_offset = offset,
            .tangent_dim = dim
        });
        offset += static_cast<Eigen::Index>(dim);
    }

    layout.total_tangent_dim = offset;
    return layout;
}

void apply_state_increment(
    State& state,
    const LinearizationLayout& layout,
    const Eigen::VectorXd& step
) {
    if (step.size() != layout.total_tangent_dim) {
        throw std::invalid_argument("Step vector dimension does not match LinearizationLayout");
    }

    // Parallel linear scan over sorted state and layout entries eliminates O(V log V) binary searches.
    const std::span<State::VariableEntry> state_entries = state.mutable_entries();
    size_t s_idx = 0;
    for (const VariableLayoutEntry& entry : layout.entries) {
        while (s_idx < state_entries.size() && state_entries[s_idx].id < entry.variable_id) {
            ++s_idx;
        }
        const auto dim = static_cast<Eigen::Index>(entry.tangent_dim);
        if (s_idx < state_entries.size() && state_entries[s_idx].id == entry.variable_id) {
            state_entries[s_idx].apply_increment(step.segment(entry.col_offset, dim));
            ++s_idx;
        } else {
            state.apply_increment(entry.variable_id, step.segment(entry.col_offset, dim));
        }
    }
}

void add_sparse_diagonal_floor_in_place(
    Eigen::SparseMatrix<double>& hessian,
    double reg_floor
) noexcept {
    if (reg_floor == 0.0) {
        return;
    }
    for (Eigen::Index col = 0; col < hessian.outerSize(); ++col) {
        for (Eigen::SparseMatrix<double>::InnerIterator it(hessian, col); it; ++it) {
            if (it.row() == col) {
                it.valueRef() += reg_floor;
                break;
            }
        }
    }
}

namespace {

// Upper-triangle off-diagonal Hessian block $H_{u,v} \in \mathbb{R}^{d_u \times d_v}$ with $u < v$.
struct UpperHessianBlock {
    size_t row_var{0};
    JacobianMatrix matrix{};
};

// Reference to an upper-triangle block $H_{v,w}$ ($v < w$) whose transpose $H_{v,w}^\top$ populates the lower triangle of column $v$.
struct LowerHessianRef {
    size_t row_var{0};
    const JacobianMatrix* upper_block{nullptr};
};

// Accumulates `delta` into `col_blocks` for `row_var`, keeping `col_blocks` sorted by `row_var`.
void accumulate_upper_hessian_block(
    std::vector<UpperHessianBlock>& col_blocks,
    size_t row_var,
    const JacobianMatrix& delta
) {
    // Fast path: in sorted pose/landmark graphs, upper blocks for a landmark are added in ascending pose order.
    if (col_blocks.empty() || col_blocks.back().row_var < row_var) {
        col_blocks.push_back(UpperHessianBlock{
            .row_var = row_var,
            .matrix = delta
        });
        return;
    }
    const auto it = std::ranges::lower_bound(
        col_blocks,
        row_var,
        {},
        &UpperHessianBlock::row_var
    );
    if (it != col_blocks.end() && it->row_var == row_var) {
        it->matrix.noalias() += delta;
        return;
    }
    col_blocks.insert(it, UpperHessianBlock{
        .row_var = row_var,
        .matrix = delta
    });
}

} // namespace

LinearizedSystem assemble_linear_system(
    const FactorGraph& graph,
    const State& state
) {
    LinearizedSystem sys;
    sys.layout = build_linearization_layout(state);

    const Eigen::Index num_cols = sys.layout.total_tangent_dim;
    if (num_cols == 0) {
        sys.hessian.resize(0, 0);
        sys.gradient.resize(0);
        sys.cost = graph.evaluate_cost(state);
        return sys;
    }

    const size_t num_vars = sys.layout.entries.size();
    sys.gradient = Eigen::VectorXd::Zero(num_cols);

    // Pre-initialize dense diagonal blocks so every variable's structural diagonal block is always present in CSC.
    std::vector<JacobianMatrix> diag_blocks(num_vars);
    for (size_t v = 0; v < num_vars; ++v) {
        const auto dim = static_cast<Eigen::Index>(sys.layout.entries[v].tangent_dim);
        diag_blocks[v] = JacobianMatrix::Zero(dim, dim);
    }

    std::vector<std::vector<UpperHessianBlock>> upper_blocks_by_col(num_vars);
    Eigen::VectorXd factor_residual;
    JacobianBlocks factor_jacobians;
    factor_jacobians.reserve(4);
    std::vector<size_t> factor_var_indices;
    factor_var_indices.reserve(4);
    double total_cost = 0.0;

    for (const auto& factor : graph.factors()) {
        factor->evaluate(state, factor_residual, factor_jacobians);
        const auto res_dim = static_cast<Eigen::Index>(factor->residual_dim());
        if (factor_residual.size() != res_dim) {
            throw std::logic_error("Factor returned unexpected residual dimension");
        }

        const double sq_norm = factor_residual.squaredNorm();
        double irls_weight = 1.0;
        if (const RobustLoss* loss = factor->robust_loss(); loss != nullptr) {
            const RobustLossEval eval = loss->evaluate(sq_norm);
            total_cost += 0.5 * eval.rho;
            irls_weight = std::max(0.0, eval.first_deriv);
        } else {
            total_cost += 0.5 * sq_norm;
        }

        const size_t arity = factor_jacobians.size();
        factor_var_indices.resize(arity);
        for (size_t a = 0; a < arity; ++a) {
            const JacobianBlock& j_a = factor_jacobians[a];
            const std::optional<size_t> var_idx = sys.layout.find_index(j_a.variable_id);
            if (!var_idx.has_value()) {
                throw std::out_of_range("Factor references VariableId absent from State");
            }
            const VariableLayoutEntry& entry_a = sys.layout.entries[*var_idx];
            const auto dim_a = static_cast<Eigen::Index>(entry_a.tangent_dim);
            if (j_a.matrix.rows() != res_dim || j_a.matrix.cols() != dim_a) {
                throw std::logic_error("Factor returned unexpected JacobianBlock dimensions");
            }
            factor_var_indices[a] = *var_idx;
        }

        if (irls_weight <= 0.0) {
            continue;
        }

        for (size_t a = 0; a < arity; ++a) {
            const size_t v_a = factor_var_indices[a];
            const VariableLayoutEntry& entry_a = sys.layout.entries[v_a];
            const JacobianMatrix& j_a = factor_jacobians[a].matrix;

            sys.gradient.segment(entry_a.col_offset, entry_a.tangent_dim).noalias() +=
                irls_weight * (j_a.transpose() * factor_residual);
            diag_blocks[v_a].noalias() += irls_weight * (j_a.transpose() * j_a);

            for (size_t b = a + 1; b < arity; ++b) {
                const size_t v_b = factor_var_indices[b];
                const JacobianMatrix& j_b = factor_jacobians[b].matrix;
                if (v_a == v_b) {
                    const JacobianMatrix cross = irls_weight * (j_a.transpose() * j_b);
                    diag_blocks[v_a].noalias() += cross + cross.transpose();
                } else if (v_a < v_b) {
                    const JacobianMatrix block_ab = irls_weight * (j_a.transpose() * j_b);
                    accumulate_upper_hessian_block(upper_blocks_by_col[v_b], v_a, block_ab);
                } else {
                    const JacobianMatrix block_ba = irls_weight * (j_b.transpose() * j_a);
                    accumulate_upper_hessian_block(upper_blocks_by_col[v_a], v_b, block_ba);
                }
            }
        }
    }

    sys.cost = total_cost;

    // Build lower-triangle block references (naturally sorted by row_var = w > u as w iterates 0 .. num_vars - 1).
    std::vector<std::vector<LowerHessianRef>> lower_refs_by_col(num_vars);
    for (size_t w = 0; w < num_vars; ++w) {
        for (const UpperHessianBlock& ub : upper_blocks_by_col[w]) {
            lower_refs_by_col[ub.row_var].push_back(LowerHessianRef{
                .row_var = w,
                .upper_block = &ub.matrix
            });
        }
    }

    // Count exact scalar nonzeros per column and populate compressed sparse column (CSC) arrays directly.
    Eigen::Index total_nnz = 0;
    for (size_t v = 0; v < num_vars; ++v) {
        const auto dim_v = static_cast<Eigen::Index>(sys.layout.entries[v].tangent_dim);
        Eigen::Index col_rows = dim_v;
        for (const UpperHessianBlock& ub : upper_blocks_by_col[v]) {
            col_rows += static_cast<Eigen::Index>(sys.layout.entries[ub.row_var].tangent_dim);
        }
        for (const LowerHessianRef& lb : lower_refs_by_col[v]) {
            col_rows += static_cast<Eigen::Index>(sys.layout.entries[lb.row_var].tangent_dim);
        }
        total_nnz += col_rows * dim_v;
    }

    sys.hessian.resize(num_cols, num_cols);
    sys.hessian.resizeNonZeros(total_nnz);

    using StorageIndex = Eigen::SparseMatrix<double>::StorageIndex;
    StorageIndex* outer_ptr = sys.hessian.outerIndexPtr();
    StorageIndex* inner_ptr = sys.hessian.innerIndexPtr();
    double* val_ptr = sys.hessian.valuePtr();

    StorageIndex write_pos = 0;
    for (size_t v = 0; v < num_vars; ++v) {
        const VariableLayoutEntry& entry_v = sys.layout.entries[v];
        const auto dim_v = static_cast<Eigen::Index>(entry_v.tangent_dim);
        const JacobianMatrix& diag_v = diag_blocks[v];

        for (Eigen::Index c = 0; c < dim_v; ++c) {
            outer_ptr[entry_v.col_offset + c] = write_pos;

            for (const UpperHessianBlock& ub : upper_blocks_by_col[v]) {
                const VariableLayoutEntry& entry_u = sys.layout.entries[ub.row_var];
                const auto dim_u = static_cast<Eigen::Index>(entry_u.tangent_dim);
                const auto base_row = static_cast<StorageIndex>(entry_u.col_offset);
                for (Eigen::Index r = 0; r < dim_u; ++r) {
                    inner_ptr[write_pos] = base_row + static_cast<StorageIndex>(r);
                    val_ptr[write_pos] = ub.matrix(r, c);
                    ++write_pos;
                }
            }

            const auto diag_base_row = static_cast<StorageIndex>(entry_v.col_offset);
            for (Eigen::Index r = 0; r < dim_v; ++r) {
                inner_ptr[write_pos] = diag_base_row + static_cast<StorageIndex>(r);
                val_ptr[write_pos] = diag_v(r, c);
                ++write_pos;
            }

            for (const LowerHessianRef& lb : lower_refs_by_col[v]) {
                const VariableLayoutEntry& entry_w = sys.layout.entries[lb.row_var];
                const auto dim_w = static_cast<Eigen::Index>(entry_w.tangent_dim);
                const auto base_row = static_cast<StorageIndex>(entry_w.col_offset);
                const JacobianMatrix& b_vw = *lb.upper_block;
                for (Eigen::Index r = 0; r < dim_w; ++r) {
                    inner_ptr[write_pos] = base_row + static_cast<StorageIndex>(r);
                    val_ptr[write_pos] = b_vw(c, r);
                    ++write_pos;
                }
            }
        }
    }
    outer_ptr[num_cols] = write_pos;

    return sys;
}

} // namespace slam

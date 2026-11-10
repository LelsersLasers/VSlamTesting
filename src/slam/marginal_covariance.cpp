#include "slam/marginal_covariance.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_set>
#include <utility>

#include <Eigen/SparseCholesky>

namespace slam {

namespace {

// Looks up the flat valuePtr index of entry (row, col) with row >= col in a compressed column-major SparseMatrix.
[[nodiscard]] std::optional<Eigen::Index> find_lower_csc_offset(
    const Eigen::SparseMatrix<double>& mat,
    Eigen::Index row,
    Eigen::Index col
) noexcept {
    using StorageIndex = Eigen::SparseMatrix<double>::StorageIndex;
    const StorageIndex* outer = mat.outerIndexPtr();
    const StorageIndex* inner = mat.innerIndexPtr();

    const StorageIndex* begin = inner + outer[col];
    const StorageIndex* end = inner + outer[col + 1];
    const auto target = static_cast<StorageIndex>(row);
    const StorageIndex* it = std::lower_bound(begin, end, target);
    if (it != end && *it == target) {
        return static_cast<Eigen::Index>(it - inner);
    }
    return std::nullopt;
}

// Evaluates Takahashi's sparse selected inverse $Z = (L D L^\top)^{-1}$ on the chordal sparsity pattern of $L$:
// $$ Z_{ij} = -\sum_{k \in \mathcal{N}(j)} L_{kj}\, Z_{\max(i,k),\,\min(i,k)} \;\;(i > j), \qquad Z_{jj} = \frac{1}{D_j} - \sum_{k \in \mathcal{N}(j)} L_{kj}\, Z_{kj} $$
[[nodiscard]] std::optional<Eigen::SparseMatrix<double>> compute_takahashi_selected_inverse(
    const Eigen::SparseMatrix<double>& unit_lower_l,
    const Eigen::VectorXd& diag_d
) {
    const Eigen::Index n = unit_lower_l.cols();
    if (diag_d.size() != n) {
        return std::nullopt;
    }
    for (Eigen::Index j = 0; j < n; ++j) {
        if (!(diag_d(j) > 1.0e-15) || !std::isfinite(diag_d(j))) {
            return std::nullopt;
        }
    }

    Eigen::SparseMatrix<double> z_mat = unit_lower_l;
    z_mat.makeCompressed();

    const auto* l_outer = unit_lower_l.outerIndexPtr();
    const auto* l_inner = unit_lower_l.innerIndexPtr();
    const double* l_vals = unit_lower_l.valuePtr();
    double* z_vals = z_mat.valuePtr();

    for (Eigen::Index j = n - 1; j >= 0; --j) {
        const Eigen::Index col_start = static_cast<Eigen::Index>(l_outer[j]);
        const Eigen::Index col_end = static_cast<Eigen::Index>(l_outer[j + 1]);
        if (col_start >= col_end || static_cast<Eigen::Index>(l_inner[col_start]) != j) {
            return std::nullopt;
        }

        const Eigen::Index strict_start = col_start + 1;

        // 1. Compute strict lower off-diagonal entries $Z_{ij}$ for $i \in \mathcal{N}(j)$.
        for (Eigen::Index idx_ij = strict_start; idx_ij < col_end; ++idx_ij) {
            const auto row_i = static_cast<Eigen::Index>(l_inner[idx_ij]);
            double sum = 0.0;

            for (Eigen::Index idx_kj = strict_start; idx_kj < col_end; ++idx_kj) {
                const auto row_k = static_cast<Eigen::Index>(l_inner[idx_kj]);
                const double l_kj = l_vals[idx_kj];
                if (l_kj == 0.0) {
                    continue;
                }

                const Eigen::Index r = std::max(row_i, row_k);
                const Eigen::Index c = std::min(row_i, row_k);
                const std::optional<Eigen::Index> z_rc_idx =
                    find_lower_csc_offset(z_mat, r, c);
                if (!z_rc_idx.has_value()) {
                    return std::nullopt;
                }
                sum += l_kj * z_vals[*z_rc_idx];
            }

            z_vals[idx_ij] = -sum;
        }

        // 2. Compute diagonal entry $Z_{jj}$.
        double z_jj = 1.0 / diag_d(j);
        for (Eigen::Index idx_kj = strict_start; idx_kj < col_end; ++idx_kj) {
            z_jj -= l_vals[idx_kj] * z_vals[idx_kj];
        }
        z_vals[col_start] = z_jj;
    }

    return z_mat;
}

// Extracts one variable's $d_v \times d_v$ marginal covariance block from $Z = (P H P^\top)^{-1}$,
// falling back to an exact sparse Cholesky solve if any entry lies outside $Z$'s sparsity pattern.
[[nodiscard]] Eigen::MatrixXd extract_variable_covariance_block(
    const VariableLayoutEntry& entry,
    const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>>& ldlt,
    const Eigen::SparseMatrix<double>* takahashi_z,
    Eigen::Index total_dim
) {
    const auto dim = static_cast<Eigen::Index>(entry.tangent_dim);
    Eigen::MatrixXd block(dim, dim);
    const auto& perm_indices = ldlt.permutationP().indices();

    if (takahashi_z != nullptr) {
        bool all_found = true;
        const double* z_vals = takahashi_z->valuePtr();

        for (Eigen::Index r = 0; r < dim && all_found; ++r) {
            const auto p_r = static_cast<Eigen::Index>(perm_indices(entry.col_offset + r));
            for (Eigen::Index c = r; c < dim; ++c) {
                const auto p_c = static_cast<Eigen::Index>(perm_indices(entry.col_offset + c));
                const Eigen::Index row = std::max(p_r, p_c);
                const Eigen::Index col = std::min(p_r, p_c);
                const std::optional<Eigen::Index> z_idx =
                    find_lower_csc_offset(*takahashi_z, row, col);
                if (!z_idx.has_value()) {
                    all_found = false;
                    break;
                }
                const double val = z_vals[*z_idx];
                block(r, c) = val;
                block(c, r) = val;
            }
        }

        if (all_found && block.allFinite()) {
            return 0.5 * (block + block.transpose());
        }
    }

    // Exact fallback: solve $H X_v = E_v$ for this variable's $d_v$ unit columns.
    Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(total_dim, dim);
    for (Eigen::Index k = 0; k < dim; ++k) {
        rhs(entry.col_offset + k, k) = 1.0;
    }
    const Eigen::MatrixXd cols = ldlt.solve(rhs);
    block = cols.middleRows(entry.col_offset, dim);
    return 0.5 * (block + block.transpose());
}

} // namespace

void MarginalCovariances::insert(utils::VariableId id, Eigen::MatrixXd covariance_block) {
    this->blocks_.insert_or_assign(id, std::move(covariance_block));
}

const Eigen::MatrixXd* MarginalCovariances::find_block(utils::VariableId id) const noexcept {
    const auto it = this->blocks_.find(id);
    if (it == this->blocks_.end()) {
        return nullptr;
    }
    return &it->second;
}

std::optional<Eigen::Matrix3d> MarginalCovariances::pose_covariance(
    utils::VariableId id
) const noexcept {
    const Eigen::MatrixXd* blk = this->find_block(id);
    if (blk == nullptr || blk->rows() != 3 || blk->cols() != 3) {
        return std::nullopt;
    }
    return Eigen::Matrix3d(*blk);
}

std::optional<Eigen::Matrix2d> MarginalCovariances::landmark_covariance(
    utils::VariableId id
) const noexcept {
    const Eigen::MatrixXd* blk = this->find_block(id);
    if (blk == nullptr || blk->rows() != 2 || blk->cols() != 2) {
        return std::nullopt;
    }
    return Eigen::Matrix2d(*blk);
}

std::optional<MarginalCovariances> compute_marginal_covariances(
    const FactorGraph& graph,
    const State& state,
    double diagonal_regularization,
    std::span<const utils::VariableId> target_variables
) {
    if (state.empty()) {
        return MarginalCovariances{};
    }

    std::unordered_set<utils::VariableId> target_filter;
    if (!target_variables.empty()) {
        target_filter.reserve(target_variables.size());
        for (utils::VariableId vid : target_variables) {
            target_filter.insert(vid);
        }
    }

    LinearizedSystem sys = assemble_linear_system(graph, state);
    const double reg = std::max(0.0, diagonal_regularization);
    if (reg > 0.0) {
        for (Eigen::Index col = 0; col < sys.hessian.outerSize(); ++col) {
            for (Eigen::SparseMatrix<double>::InnerIterator it(sys.hessian, col); it; ++it) {
                if (it.row() == col) {
                    it.valueRef() += reg;
                    break;
                }
            }
        }
    }

    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt;
    ldlt.compute(sys.hessian);
    if (ldlt.info() != Eigen::Success) {
        return std::nullopt;
    }

    Eigen::SparseMatrix<double> unit_lower_l(ldlt.matrixL());
    unit_lower_l.makeCompressed();

    const std::optional<Eigen::SparseMatrix<double>> takahashi_z =
        compute_takahashi_selected_inverse(unit_lower_l, ldlt.vectorD());

    MarginalCovariances marginals;
    for (const VariableLayoutEntry& entry : sys.layout.entries) {
        if (!target_filter.empty() && !target_filter.contains(entry.variable_id)) {
            continue;
        }
        Eigen::MatrixXd cov_block = extract_variable_covariance_block(
            entry,
            ldlt,
            takahashi_z.has_value() ? &(*takahashi_z) : nullptr,
            sys.layout.total_tangent_dim
        );
        if (!cov_block.allFinite()) {
            return std::nullopt;
        }
        marginals.insert(entry.variable_id, std::move(cov_block));
    }

    return marginals;
}

} // namespace slam

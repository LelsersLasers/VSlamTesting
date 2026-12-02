#include "slam/marginal_covariance.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_set>
#include <utility>
#include <vector>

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
// Exploits chordality of $L$ ($\{r_{a+1}, \dots, r_{m-1}\} \subseteq \mathcal{N}(r_a)$) and symmetry of $Z$
// to accumulate off-diagonal pairs in a single forward linear scan per neighbor column without binary searches.
[[nodiscard]] std::optional<Eigen::SparseMatrix<double>> compute_takahashi_selected_inverse(
    Eigen::SparseMatrix<double> z_mat,
    const Eigen::VectorXd& diag_d
) {
    const Eigen::Index n = z_mat.cols();
    if (diag_d.size() != n) {
        return std::nullopt;
    }
    for (Eigen::Index j = 0; j < n; ++j) {
        if (!(diag_d(j) > 1.0e-15) || !std::isfinite(diag_d(j))) {
            return std::nullopt;
        }
    }

    z_mat.makeCompressed();

    const auto* l_outer = z_mat.outerIndexPtr();
    const auto* l_inner = z_mat.innerIndexPtr();
    // Because column j only reads L in column j and Z in already-computed columns row_a > j,
    // z_vals can be updated in place from right to left (j = n - 1 .. 0).
    double* z_vals = z_mat.valuePtr();

    std::vector<double> col_sum;
    col_sum.reserve(64);

    for (Eigen::Index j = n - 1; j >= 0; --j) {
        const Eigen::Index col_start = static_cast<Eigen::Index>(l_outer[j]);
        const Eigen::Index col_end = static_cast<Eigen::Index>(l_outer[j + 1]);
        if (col_start >= col_end || static_cast<Eigen::Index>(l_inner[col_start]) != j) {
            return std::nullopt;
        }

        const Eigen::Index strict_start = col_start + 1;
        const auto m = static_cast<size_t>(col_end - strict_start);
        col_sum.assign(m, 0.0);

        // 1. Accumulate $\sum_{b} L_{r_b, j} Z_{\max(r_a, r_b), \min(r_a, r_b)}$ for $a = 0 \dots m-1$.
        for (size_t a = 0; a < m; ++a) {
            const Eigen::Index idx_a = strict_start + static_cast<Eigen::Index>(a);
            const auto row_a = static_cast<Eigen::Index>(l_inner[idx_a]);
            const double l_a = z_vals[idx_a];

            const Eigen::Index ra_start = static_cast<Eigen::Index>(l_outer[row_a]);
            const Eigen::Index ra_end = static_cast<Eigen::Index>(l_outer[row_a + 1]);
            col_sum[a] += l_a * z_vals[ra_start];

            Eigen::Index p = ra_start + 1;
            for (size_t b = a + 1; b < m; ++b) {
                const Eigen::Index idx_b = strict_start + static_cast<Eigen::Index>(b);
                const auto row_b = l_inner[idx_b];
                while (p < ra_end && l_inner[p] < row_b) {
                    ++p;
                }
                if (p >= ra_end || l_inner[p] != row_b) {
                    return std::nullopt;
                }
                const double z_ba = z_vals[p];
                col_sum[a] += z_vals[idx_b] * z_ba;
                col_sum[b] += l_a * z_ba;
                ++p;
            }
        }

        // 2. Write strict lower entries $Z_{r_a, j} = -\text{col\_sum}[a]$ and diagonal $Z_{jj}$.
        double z_jj = 1.0 / diag_d(j);
        for (size_t a = 0; a < m; ++a) {
            const Eigen::Index idx_a = strict_start + static_cast<Eigen::Index>(a);
            const double l_ij = z_vals[idx_a];
            const double z_ij = -col_sum[a];
            z_vals[idx_a] = z_ij;
            z_jj -= l_ij * z_ij;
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
    LinearizedSystem sys,
    double diagonal_regularization,
    std::span<const utils::VariableId> target_variables
) {
    if (sys.layout.entries.empty()) {
        return MarginalCovariances{};
    }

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

    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> local_ldlt;
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>>& ldlt =
        (sys.analyzed_ldlt != nullptr) ? *sys.analyzed_ldlt : local_ldlt;
    if (sys.analyzed_ldlt != nullptr) {
        ldlt.factorize(sys.hessian);
    } else {
        ldlt.compute(sys.hessian);
    }
    if (ldlt.info() != Eigen::Success ||
        (ldlt.vectorD().array() <= 1.0e-15).any()) {
        return std::nullopt;
    }

    const std::optional<Eigen::SparseMatrix<double>> takahashi_z =
        compute_takahashi_selected_inverse(
            Eigen::SparseMatrix<double>(ldlt.matrixL()),
            ldlt.vectorD()
        );

    MarginalCovariances marginals;
    if (target_variables.empty()) {
        for (const VariableLayoutEntry& entry : sys.layout.entries) {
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
    } else {
        for (utils::VariableId vid : target_variables) {
            const std::optional<size_t> idx = sys.layout.find_index(vid);
            if (!idx.has_value()) {
                continue;
            }
            const VariableLayoutEntry& entry = sys.layout.entries[*idx];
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
    }

    return marginals;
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
    return compute_marginal_covariances(
        assemble_linear_system(graph, state),
        diagonal_regularization,
        target_variables
    );
}

} // namespace slam

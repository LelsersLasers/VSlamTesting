#include "tracking/hungarian.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace tracking {

// Solves gated minimum-cost bipartite assignment by augmenting the R x C cost matrix
// with R dedicated slack columns (cost = max_valid_cost + 1.0) and running the
// O(R^2 (C + R)) Kuhn-Munkres / Jonker-Volgenant shortest augmenting path algorithm.
std::vector<AssignmentPair> solve_hungarian(
    const Eigen::MatrixXd& cost_matrix,
    double max_valid_cost
) {
    const int32_t num_rows = static_cast<int32_t>(cost_matrix.rows());
    const int32_t num_cols = static_cast<int32_t>(cost_matrix.cols());
    if (num_rows <= 0 || num_cols <= 0) {
        return {};
    }

    // Augment with one slack column per row so any row can remain unmatched at cost slack_cost
    // rather than being forced to take a gated-out pair.
    const int32_t aug_cols = num_cols + num_rows;
    const double slack_cost = max_valid_cost + 1.0;
    const double forbidden_cost = 1.0e9;

    Eigen::MatrixXd aug_cost = Eigen::MatrixXd::Constant(num_rows, aug_cols, forbidden_cost);
    for (int32_t r = 0; r < num_rows; ++r) {
        for (int32_t c = 0; c < num_cols; ++c) {
            const double val = cost_matrix(r, c);
            if (std::isfinite(val) && val <= max_valid_cost) {
                aug_cost(r, c) = val;
            }
        }
        aug_cost(r, num_cols + r) = slack_cost;
    }

    // 1-indexed potentials u (rows 1..R), v (cols 1..aug_cols), and column match array p.
    const size_t n = static_cast<size_t>(num_rows);
    const size_t m = static_cast<size_t>(aug_cols);
    std::vector<double> u(n + 1, 0.0);
    std::vector<double> v(m + 1, 0.0);
    std::vector<size_t> p(m + 1, 0);
    std::vector<size_t> way(m + 1, 0);

    for (size_t i = 1; i <= n; ++i) {
        p[0] = i;
        size_t j0 = 0;
        std::vector<double> minv(m + 1, std::numeric_limits<double>::infinity());
        std::vector<uint8_t> used(m + 1, 0);

        do {
            used[j0] = 1;
            const size_t i0 = p[j0];
            double delta = std::numeric_limits<double>::infinity();
            size_t j1 = 0;

            for (size_t j = 1; j <= m; ++j) {
                if (used[j] != 0) {
                    continue;
                }
                const double cur =
                    aug_cost(static_cast<Eigen::Index>(i0 - 1), static_cast<Eigen::Index>(j - 1)) -
                    u[i0] - v[j];
                if (cur < minv[j]) {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if (minv[j] < delta) {
                    delta = minv[j];
                    j1 = j;
                }
            }

            for (size_t j = 0; j <= m; ++j) {
                if (used[j] != 0) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);

        // Augment matching along the shortest path stored in way[].
        do {
            const size_t j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    // Extract matched (row, col) pairs that correspond to real columns within max_valid_cost.
    std::vector<int32_t> row_match(n, -1);
    for (size_t j = 1; j <= static_cast<size_t>(num_cols); ++j) {
        if (p[j] > 0 && p[j] <= n) {
            row_match[p[j] - 1] = static_cast<int32_t>(j - 1);
        }
    }

    std::vector<AssignmentPair> matches;
    matches.reserve(n);
    for (int32_t r = 0; r < num_rows; ++r) {
        const int32_t c = row_match[static_cast<size_t>(r)];
        if (c >= 0 && c < num_cols) {
            const double cost = cost_matrix(r, c);
            if (std::isfinite(cost) && cost <= max_valid_cost) {
                matches.push_back(AssignmentPair{
                    .row = r,
                    .col = c,
                    .cost = cost
                });
            }
        }
    }

    return matches;
}

} // namespace tracking

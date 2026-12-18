#include "tracking/hungarian.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace tracking {

namespace {

// Range of valid finite entries in a cost matrix.
struct ValidCostBounds {
    double min_cost{0.0};
    double max_cost{0.0};
};

// Finds the minimum and maximum finite entries in cost_matrix that do not exceed max_valid_cost.
[[nodiscard]] std::optional<ValidCostBounds> find_valid_cost_bounds(
    const Eigen::MatrixXd& cost_matrix,
    double max_valid_cost
) noexcept {
    if (std::isnan(max_valid_cost)) {
        return std::nullopt;
    }

    double min_val = std::numeric_limits<double>::infinity();
    double max_val = -std::numeric_limits<double>::infinity();
    bool found_any = false;

    for (Eigen::Index r = 0; r < cost_matrix.rows(); ++r) {
        for (Eigen::Index c = 0; c < cost_matrix.cols(); ++c) {
            const double val = cost_matrix(r, c);
            if (std::isfinite(val) && val <= max_valid_cost) {
                min_val = std::min(min_val, val);
                max_val = std::max(max_val, val);
                found_any = true;
            }
        }
    }

    if (!found_any) {
        return std::nullopt;
    }
    return ValidCostBounds{
        .min_cost = min_val,
        .max_cost = max_val
    };
}

} // namespace

// Solves gated minimum-cost bipartite assignment by augmenting the R x C cost matrix
// with R dedicated slack columns and running the O(R^2 (C + R)) Jonker-Volgenant
// shortest augmenting path algorithm.
std::vector<AssignmentPair> solve_hungarian(
    const Eigen::MatrixXd& cost_matrix,
    double max_valid_cost
) {
    if (cost_matrix.rows() <= 0 || cost_matrix.cols() <= 0) {
        return {};
    }

    const std::optional<ValidCostBounds> bounds =
        find_valid_cost_bounds(cost_matrix, max_valid_cost);
    if (!bounds.has_value()) {
        return {};
    }

    const size_t num_rows = static_cast<size_t>(cost_matrix.rows());
    const size_t num_cols = static_cast<size_t>(cost_matrix.cols());
    const size_t aug_cols = num_cols + num_rows;

    // Shift valid costs to be non-negative and derive finite slack and forbidden costs dynamically.
    const double cost_offset = std::min(0.0, bounds->min_cost);
    const double slack_cost = (bounds->max_cost - cost_offset) + 1.0;
    const double forbidden_cost =
        (static_cast<double>(num_rows) + 2.0) * slack_cost + 1.0;
    if (!std::isfinite(slack_cost) || !std::isfinite(forbidden_cost)) {
        return {};
    }

    Eigen::MatrixXd aug_cost = Eigen::MatrixXd::Constant(
        static_cast<Eigen::Index>(num_rows),
        static_cast<Eigen::Index>(aug_cols),
        forbidden_cost
    );
    for (size_t r = 0; r < num_rows; ++r) {
        const Eigen::Index r_idx = static_cast<Eigen::Index>(r);
        for (size_t c = 0; c < num_cols; ++c) {
            const Eigen::Index c_idx = static_cast<Eigen::Index>(c);
            const double val = cost_matrix(r_idx, c_idx);
            if (std::isfinite(val) && val <= max_valid_cost) {
                aug_cost(r_idx, c_idx) = val - cost_offset;
            }
        }
        aug_cost(r_idx, static_cast<Eigen::Index>(num_cols + r)) = slack_cost;
    }

    // 1-indexed potentials u (rows 1..R), v (cols 1..aug_cols), and column match array p.
    std::vector<double> u(num_rows + 1, 0.0);
    std::vector<double> v(aug_cols + 1, 0.0);
    std::vector<size_t> p(aug_cols + 1, 0);
    std::vector<size_t> way(aug_cols + 1, 0);
    std::vector<double> minv(aug_cols + 1, std::numeric_limits<double>::infinity());
    std::vector<uint8_t> used(aug_cols + 1, 0);

    for (size_t i = 1; i <= num_rows; ++i) {
        p[0] = i;
        size_t j0 = 0;
        std::ranges::fill(minv, std::numeric_limits<double>::infinity());
        std::ranges::fill(used, uint8_t{0});

        do {
            used[j0] = 1;
            const size_t i0 = p[j0];
            double delta = std::numeric_limits<double>::infinity();
            size_t j1 = 0;

            for (size_t j = 1; j <= aug_cols; ++j) {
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

            for (size_t j = 0; j <= aug_cols; ++j) {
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
    std::vector<std::optional<size_t>> row_match(num_rows, std::nullopt);
    for (size_t j = 1; j <= num_cols; ++j) {
        if (p[j] > 0 && p[j] <= num_rows) {
            row_match[p[j] - 1] = j - 1;
        }
    }

    std::vector<AssignmentPair> matches;
    matches.reserve(num_rows);
    for (size_t r = 0; r < num_rows; ++r) {
        if (!row_match[r].has_value()) {
            continue;
        }
        const size_t c = *row_match[r];
        const double cost = cost_matrix(
            static_cast<Eigen::Index>(r),
            static_cast<Eigen::Index>(c)
        );
        if (std::isfinite(cost) && cost <= max_valid_cost) {
            matches.push_back(AssignmentPair{
                .row = r,
                .col = c,
                .cost = cost
            });
        }
    }

    return matches;
}

} // namespace tracking

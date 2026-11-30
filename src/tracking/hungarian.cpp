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

GatedAssociationResult classify_gated_associations(
    const Eigen::MatrixXd& maha_matrix,
    std::span<const AssignmentPair> candidate_matches,
    std::span<const Eigen::Vector2d> col_positions_m,
    std::span<const uint8_t> row_priority,
    const GatedAssociationConfig& config,
    std::span<const uint8_t> candidate_exempt_mask
) {
    const size_t num_rows =
        maha_matrix.rows() > 0 ? static_cast<size_t>(maha_matrix.rows()) : 0;
    const size_t num_cols =
        maha_matrix.cols() > 0 ? static_cast<size_t>(maha_matrix.cols()) : 0;

    GatedAssociationResult result{
        .row_matched_col = std::vector<std::optional<size_t>>(num_rows, std::nullopt),
        .row_ambiguous_maha = std::vector<std::optional<double>>(num_rows, std::nullopt),
        .col_matched_row = std::vector<std::optional<size_t>>(num_cols, std::nullopt),
        .col_ambiguous_row = std::vector<std::optional<size_t>>(num_cols, std::nullopt),
        .col_mahalanobis = std::vector<double>(num_cols, 0.0)
    };

    constexpr double inf = std::numeric_limits<double>::infinity();
    std::vector<double> row_assigned_maha(num_rows, inf);
    std::vector<double> col_assigned_maha(num_cols, inf);
    for (const AssignmentPair& pair : candidate_matches) {
        if (pair.row >= num_rows || pair.col >= num_cols) {
            continue;
        }
        const double maha = maha_matrix(
            static_cast<Eigen::Index>(pair.row),
            static_cast<Eigen::Index>(pair.col)
        );
        row_assigned_maha[pair.row] = maha;
        col_assigned_maha[pair.col] = maha;
    }

    struct EvaluatedCandidate {
        AssignmentPair pair{};
        double best_maha{0.0};
        std::vector<size_t> competing_cols{};
        std::vector<size_t> competing_rows{};
        bool is_ambiguous{false};
    };

    std::vector<EvaluatedCandidate> evaluated;
    evaluated.reserve(candidate_matches.size());

    // Pass 1 (read-only): evaluate each candidate match for competing columns or rows.
    for (size_t k = 0; k < candidate_matches.size(); ++k) {
        const AssignmentPair& pair = candidate_matches[k];
        if (pair.row >= num_rows || pair.col >= num_cols) {
            continue;
        }

        const size_t r = pair.row;
        const size_t c = pair.col;
        const double best_maha = row_assigned_maha[r];
        const double max_comp_maha =
            std::min(config.mahalanobis_gate, best_maha + config.ambiguous_mahalanobis_margin);
        const bool is_exempt =
            k < candidate_exempt_mask.size() && candidate_exempt_mask[k] != 0;

        std::vector<size_t> competing_cols;
        std::vector<size_t> competing_rows;

        if (!is_exempt) {
            for (size_t j = 0; j < num_cols; ++j) {
                if (j == c) {
                    continue;
                }
                const double alt_maha =
                    maha_matrix(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(j));
                // Ignore a column already matched to another row with much lower Mahalanobis distance.
                if (col_assigned_maha[j] + config.ambiguous_mahalanobis_margin < alt_maha) {
                    continue;
                }
                if (alt_maha <= max_comp_maha) {
                    const bool distinct_separation =
                        (c < col_positions_m.size() && j < col_positions_m.size())
                            ? ((col_positions_m[j] - col_positions_m[c]).norm() >
                               config.min_ambiguous_col_separation_m)
                            : true;
                    if (distinct_separation) {
                        competing_cols.push_back(j);
                    }
                }
            }

            const uint8_t assigned_priority =
                r < row_priority.size() ? row_priority[r] : uint8_t{0};
            for (size_t i = 0; i < num_rows; ++i) {
                if (i == r) {
                    continue;
                }
                const uint8_t alt_priority =
                    i < row_priority.size() ? row_priority[i] : uint8_t{0};
                if (assigned_priority > alt_priority) {
                    continue;
                }
                const double alt_maha =
                    maha_matrix(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(c));
                // Ignore a row already matched to another column with much lower Mahalanobis distance.
                if (row_assigned_maha[i] + config.ambiguous_mahalanobis_margin < alt_maha) {
                    continue;
                }
                if (alt_maha <= max_comp_maha) {
                    competing_rows.push_back(i);
                }
            }
        }

        const bool is_ambiguous = !competing_cols.empty() || !competing_rows.empty();
        evaluated.push_back(EvaluatedCandidate{
            .pair = pair,
            .best_maha = best_maha,
            .competing_cols = std::move(competing_cols),
            .competing_rows = std::move(competing_rows),
            .is_ambiguous = is_ambiguous
        });
    }

    // Pass 2: commit all unambiguous matches first so they cannot be clobbered by another pair's competitors.
    for (const EvaluatedCandidate& ev : evaluated) {
        if (ev.is_ambiguous) {
            continue;
        }
        result.row_matched_col[ev.pair.row] = ev.pair.col;
        result.col_matched_row[ev.pair.col] = ev.pair.row;
        result.col_mahalanobis[ev.pair.col] = ev.best_maha;
    }

    // Pass 3: record ambiguity diagnostics for rejected pairs and their unmatched competitors.
    for (const EvaluatedCandidate& ev : evaluated) {
        if (!ev.is_ambiguous) {
            continue;
        }
        const size_t r = ev.pair.row;
        const size_t c = ev.pair.col;

        result.row_ambiguous_maha[r] = ev.best_maha;
        for (size_t alt_r : ev.competing_rows) {
            if (!result.row_matched_col[alt_r].has_value() &&
                !result.row_ambiguous_maha[alt_r].has_value()) {
                result.row_ambiguous_maha[alt_r] = maha_matrix(
                    static_cast<Eigen::Index>(alt_r),
                    static_cast<Eigen::Index>(c)
                );
            }
        }

        auto mark_col_ambiguous = [&](size_t col_idx, double maha_dist) {
            if (result.col_matched_row[col_idx].has_value()) {
                return;
            }
            result.col_ambiguous_row[col_idx] = r;
            result.col_mahalanobis[col_idx] = maha_dist;
        };

        mark_col_ambiguous(c, ev.best_maha);
        for (size_t alt_c : ev.competing_cols) {
            const double alt_maha = maha_matrix(
                static_cast<Eigen::Index>(r),
                static_cast<Eigen::Index>(alt_c)
            );
            mark_col_ambiguous(alt_c, alt_maha);
        }
    }

    // Pass 4: flag any remaining unmatched column that still lies inside any row's gate
    // so it does not spawn a duplicate track or landmark.
    for (size_t c = 0; c < num_cols; ++c) {
        if (result.col_matched_row[c].has_value() ||
            result.col_ambiguous_row[c].has_value()) {
            continue;
        }
        std::optional<size_t> best_r;
        double best_maha = std::numeric_limits<double>::infinity();
        for (size_t r = 0; r < num_rows; ++r) {
            const double d_maha =
                maha_matrix(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c));
            if (d_maha <= config.mahalanobis_gate && d_maha < best_maha) {
                best_maha = d_maha;
                best_r = r;
            }
        }
        if (best_r.has_value()) {
            result.col_ambiguous_row[c] = *best_r;
            result.col_mahalanobis[c] = best_maha;
        }
    }

    return result;
}

} // namespace tracking

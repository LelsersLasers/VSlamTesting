#include "tracking/gated_association.hpp"

#include <algorithm>
#include <limits>
#include <utility>

namespace tracking {

namespace {

struct EvaluatedCandidate {
    AssignmentPair pair{};
    double best_maha{0.0};
    std::vector<size_t> competing_cols{};
    std::vector<size_t> competing_rows{};
    bool is_ambiguous{false};
};

// Pass 1 (read-only): evaluate each candidate match for competing columns or rows.
[[nodiscard]] std::vector<EvaluatedCandidate> evaluate_candidate_ambiguities(
    const Eigen::MatrixXd& maha_matrix,
    std::span<const AssignmentPair> candidate_matches,
    std::span<const Eigen::Vector2d> col_positions_m,
    std::span<const uint8_t> row_priority,
    const GatedAssociationConfig& config,
    std::span<const uint8_t> candidate_exempt_mask,
    size_t num_rows,
    size_t num_cols
) {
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

    const double min_sep_m = utils::siValue(config.min_ambiguous_col_separation);
    std::vector<EvaluatedCandidate> evaluated;
    evaluated.reserve(candidate_matches.size());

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
                            ? ((col_positions_m[j] - col_positions_m[c]).norm() > min_sep_m)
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

    return evaluated;
}

// Pass 2: commit all unambiguous matches first so they cannot be clobbered by another pair's competitors.
void commit_unambiguous_matches(
    std::span<const EvaluatedCandidate> evaluated,
    GatedAssociationResult& result
) noexcept {
    for (const EvaluatedCandidate& ev : evaluated) {
        if (ev.is_ambiguous) {
            continue;
        }
        result.row_matched_col[ev.pair.row] = ev.pair.col;
        result.col_matched_row[ev.pair.col] = ev.pair.row;
        result.col_mahalanobis[ev.pair.col] = ev.best_maha;
    }
}

// Pass 3: record ambiguity diagnostics for rejected pairs and their unmatched competitors.
void record_ambiguity_diagnostics(
    const Eigen::MatrixXd& maha_matrix,
    std::span<const EvaluatedCandidate> evaluated,
    GatedAssociationResult& result
) noexcept {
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
}

// Pass 4: flag any remaining unmatched column that still lies inside any row's gate
// so it does not spawn a duplicate track or landmark.
void flag_gated_unmatched_columns(
    const Eigen::MatrixXd& maha_matrix,
    double mahalanobis_gate,
    size_t num_rows,
    size_t num_cols,
    GatedAssociationResult& result
) noexcept {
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
            if (d_maha <= mahalanobis_gate && d_maha < best_maha) {
                best_maha = d_maha;
                best_r = r;
            }
        }
        if (best_r.has_value()) {
            result.col_ambiguous_row[c] = *best_r;
            result.col_mahalanobis[c] = best_maha;
        }
    }
}

} // namespace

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

    const std::vector<EvaluatedCandidate> evaluated = evaluate_candidate_ambiguities(
        maha_matrix,
        candidate_matches,
        col_positions_m,
        row_priority,
        config,
        candidate_exempt_mask,
        num_rows,
        num_cols
    );
    commit_unambiguous_matches(evaluated, result);
    record_ambiguity_diagnostics(maha_matrix, evaluated, result);
    flag_gated_unmatched_columns(
        maha_matrix,
        config.mahalanobis_gate,
        num_rows,
        num_cols,
        result
    );

    return result;
}

} // namespace tracking

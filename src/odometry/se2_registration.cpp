#include "odometry/se2_registration.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/SVD>

namespace odometry {

namespace {

// Returns the larger eigenvalue $\lambda_{\max}(\Sigma)$ of a symmetric $2 \times 2$ covariance matrix:
// $$ \lambda_{\max} = \frac{\Sigma_{00} + \Sigma_{11}}{2} + \sqrt{\left(\frac{\Sigma_{00} - \Sigma_{11}}{2}\right)^2 + \Sigma_{01}^2} $$
[[nodiscard]] double max_eigenvalue_2x2(const Eigen::Matrix2d& cov) noexcept {
    const double half_trace = 0.5 * (cov(0, 0) + cov(1, 1));
    const double half_diff = 0.5 * (cov(0, 0) - cov(1, 1));
    return half_trace + std::hypot(half_diff, cov(0, 1));
}

// Returns true when an observation is too distant or has extreme near-horizon covariance.
[[nodiscard]] bool is_near_horizon_or_unreliable(
    const mapping::LocalConeObservation& obs,
    const RegistrationConfig& config
) noexcept {
    if (utils::norm(obs.position) > config.max_registration_range) {
        return true;
    }
    const Eigen::Matrix2d cov_m2 = utils::siValue(obs.covariance);
    return max_eigenvalue_2x2(cov_m2) > config.max_observation_variance_m2;
}

// Evaluates Huber robust weight $\gamma(d_M)$ for Mahalanobis distance $d_M$:
// $$ \gamma(d_M) = \begin{cases} 1, & d_M \le \delta_H \\ \delta_H / d_M, & d_M > \delta_H \end{cases} $$
[[nodiscard]] double huber_weight(double mahalanobis_dist, double threshold) noexcept {
    if (mahalanobis_dist <= threshold || mahalanobis_dist <= 1.0e-12) {
        return 1.0;
    }
    return threshold / mahalanobis_dist;
}

// Computes the Schur-complement conditional lateral variance $\sigma_{y\mid x}^2 = \Sigma_{11} - \Sigma_{01}^2 / \Sigma_{00}$,
// which strips correlated radial-depth variance while preserving pixel/confidence-scaled lateral variance.
[[nodiscard]] double conditional_lateral_variance(const Eigen::Matrix2d& cov) noexcept {
    const double var_x = std::max(1.0e-9, cov(0, 0));
    const double schur_y = cov(1, 1) - (cov(0, 1) * cov(1, 0)) / var_x;
    return std::max(1.0e-6, schur_y);
}

// Decoupled vehicle-frame longitudinal and lateral measurement variances $(\sigma_{x,i}^2, \sigma_{y,i}^2)$:
// $$ \sigma_{x,i}^2 = \Sigma_{p,i}(0,0) + \Sigma_{q,i}(0,0) + \sigma_{x,\text{floor}}^2 $$
// $$ \sigma_{y,i}^2 = \sigma_{y\mid x,p}^2 + \sigma_{y\mid x,q}^2 + \alpha_{\text{rad}}\bigl(\sigma_{\text{rad},y,p}^2 + \sigma_{\text{rad},y,q}^2\bigr) + \sigma_{y,\text{floor}}^2 $$
struct DecoupledVariances {
    double var_x_m2{1.0};
    double var_y_m2{1.0};
    double mean_x_m{1.0};
};

[[nodiscard]] DecoupledVariances compute_decoupled_variances(
    const ConeCorrespondence& corr,
    const RegistrationConfig& config
) noexcept {
    const Eigen::Vector2d p_m = utils::siValue(corr.curr_observation.position);
    const Eigen::Vector2d q_m = utils::siValue(corr.prev_observation.position);
    const Eigen::Matrix2d cov_p = utils::siValue(corr.curr_observation.covariance);
    const Eigen::Matrix2d cov_q = utils::siValue(corr.prev_observation.covariance);

    const double floor_x_m = utils::siValue(config.longitudinal_sigma_floor);
    const double floor_y_m = utils::siValue(config.lateral_sigma_floor);
    const double mean_x_m = std::max(1.0, 0.5 * (p_m.x() + q_m.x()));

    const double cond_y_p = conditional_lateral_variance(cov_p);
    const double cond_y_q = conditional_lateral_variance(cov_q);
    const double radial_y_p = std::max(0.0, cov_p(1, 1) - cond_y_p);
    const double radial_y_q = std::max(0.0, cov_q(1, 1) - cond_y_q);
    const double radial_weight = std::max(0.0, config.uncorrelated_radial_lateral_weight);

    const double var_x_m2 = std::max(
        1.0e-6,
        cov_p(0, 0) + cov_q(0, 0) + floor_x_m * floor_x_m
    );
    const double var_y_m2 = std::max(
        1.0e-6,
        cond_y_p + cond_y_q +
            radial_weight * (radial_y_p + radial_y_q) +
            floor_y_m * floor_y_m
    );

    return DecoupledVariances{
        .var_x_m2 = var_x_m2,
        .var_y_m2 = var_y_m2,
        .mean_x_m = mean_x_m
    };
}

// Expands an optional subset index list into explicit correspondence indices.
[[nodiscard]] std::vector<size_t> resolve_active_indices(
    size_t total_count,
    const std::vector<size_t>& subset_indices
) {
    if (!subset_indices.empty()) {
        return subset_indices;
    }
    std::vector<size_t> all_indices(total_count);
    std::iota(all_indices.begin(), all_indices.end(), 0);
    return all_indices;
}

// Returns true when the current-frame positions in active_indices have non-zero spatial spread.
[[nodiscard]] bool has_nondegenerate_point_spread(
    const std::vector<ConeCorrespondence>& correspondences,
    const std::vector<size_t>& active_indices
) noexcept {
    if (active_indices.size() < 2) {
        return false;
    }
    Eigen::Vector2d mean_p = Eigen::Vector2d::Zero();
    for (size_t idx : active_indices) {
        mean_p += utils::siValue(correspondences[idx].curr_observation.position);
    }
    mean_p /= static_cast<double>(active_indices.size());

    double spread_p_sq = 0.0;
    for (size_t idx : active_indices) {
        const Eigen::Vector2d dp =
            utils::siValue(correspondences[idx].curr_observation.position) - mean_p;
        spread_p_sq += dp.squaredNorm();
    }
    return spread_p_sq > 1.0e-8;
}

// Evaluates the non-holonomic circular-arc kinematic residual and Jacobian:
// $$ r_{\text{nh}}(\Delta x, \Delta y, \Delta\psi) = \Delta y - \frac{1}{2}\,\Delta x\,\Delta\psi, \quad J_{\text{nh}} = \begin{bmatrix} -\frac{1}{2}\Delta\psi & 1 & -\frac{1}{2}\Delta x \end{bmatrix} $$
struct NonHolonomicConstraintEval {
    double residual_m{0.0};
    Eigen::Vector3d jacobian{Eigen::Vector3d::Zero()};
    double information_inv_m2{1.0};
};

[[nodiscard]] NonHolonomicConstraintEval evaluate_nonholonomic_constraint(
    const geometry::Pose2d& relative_pose,
    const RegistrationConfig& config
) noexcept {
    const double dx_m = utils::siValue(relative_pose.x());
    const double dy_m = utils::siValue(relative_pose.y());
    const double dpsi_rad = utils::siValue(relative_pose.yaw);
    const double sigma_nh_m = std::max(
        1.0e-4,
        utils::siValue(config.nonholonomic_lateral_sigma)
    );

    return NonHolonomicConstraintEval{
        .residual_m = dy_m - 0.5 * dx_m * dpsi_rad,
        .jacobian = Eigen::Vector3d(-0.5 * dpsi_rad, 1.0, -0.5 * dx_m),
        .information_inv_m2 = 1.0 / (sigma_nh_m * sigma_nh_m)
    };
}

// Evaluates robust consensus score and collects inlier indices for a candidate SE(2) pose.
struct ConsensusHypothesis {
    geometry::Pose2d pose{geometry::Pose2d::identity()};
    std::vector<size_t> inliers{};
    double truncated_cost{std::numeric_limits<double>::infinity()};
};

[[nodiscard]] ConsensusHypothesis score_pose_hypothesis(
    const std::vector<ConeCorrespondence>& correspondences,
    const geometry::Pose2d& candidate_pose,
    const RegistrationConfig& config
) {
    ConsensusHypothesis hyp;
    hyp.pose = candidate_pose;
    hyp.inliers.reserve(correspondences.size());

    const double mahalanobis_gate = config.consensus_mahalanobis_gate;
    const double gate_sq = mahalanobis_gate * mahalanobis_gate;
    double total_cost = 0.0;

    for (size_t i = 0; i < correspondences.size(); ++i) {
        const Se2ResidualEvaluation eval = evaluate_se2_residual_and_jacobian(
            correspondences[i],
            candidate_pose,
            config
        );
        const double d2 = eval.mahalanobis_distance * eval.mahalanobis_distance;
        if (eval.mahalanobis_distance <= mahalanobis_gate) {
            hyp.inliers.push_back(i);
            total_cost += d2;
        } else {
            total_cost += gate_sq;
        }
    }

    hyp.truncated_cost = total_cost;
    return hyp;
}

// Runs deterministic 2-point minimal subset consensus to find the largest mutually consistent inlier set.
[[nodiscard]] ConsensusHypothesis find_consensus_inliers(
    const std::vector<ConeCorrespondence>& correspondences,
    const RegistrationConfig& config
) {
    // Rank candidate indices by descending precision weight so the most reliable cones generate hypotheses.
    std::vector<size_t> ranked_indices(correspondences.size());
    std::iota(ranked_indices.begin(), ranked_indices.end(), 0);
    std::ranges::sort(ranked_indices, [&](size_t a, size_t b) {
        return correspondences[a].weight > correspondences[b].weight;
    });

    const size_t pool_size =
        std::min(ranked_indices.size(), config.max_consensus_candidates);
    const double min_baseline_m = utils::siValue(config.min_pair_baseline);
    const double max_mismatch_m = utils::siValue(config.max_pair_distance_mismatch);

    ConsensusHypothesis best_hyp;

    // Evaluate all well-separated 2-point minimal subsets from the top-weighted pool using non-holonomic SE(2).
    for (size_t idx_a = 0; idx_a < pool_size; ++idx_a) {
        const size_t i = ranked_indices[idx_a];
        const Eigen::Vector2d p_i = utils::siValue(correspondences[i].curr_observation.position);
        const Eigen::Vector2d q_i = utils::siValue(correspondences[i].prev_observation.position);

        for (size_t idx_b = idx_a + 1; idx_b < pool_size; ++idx_b) {
            const size_t j = ranked_indices[idx_b];
            const Eigen::Vector2d p_j = utils::siValue(correspondences[j].curr_observation.position);
            const Eigen::Vector2d q_j = utils::siValue(correspondences[j].prev_observation.position);

            const double dist_curr = (p_i - p_j).norm();
            const double dist_prev = (q_i - q_j).norm();
            if (dist_curr < min_baseline_m ||
                std::abs(dist_curr - dist_prev) > max_mismatch_m) {
                continue;
            }

            const std::optional<geometry::Pose2d> pair_pose =
                solve_nonholonomic_se2(correspondences, {i, j}, config);
            if (!pair_pose.has_value()) {
                continue;
            }

            ConsensusHypothesis cand = score_pose_hypothesis(
                correspondences,
                *pair_pose,
                config
            );
            const bool better =
                (cand.inliers.size() > best_hyp.inliers.size()) ||
                (cand.inliers.size() == best_hyp.inliers.size() &&
                 cand.truncated_cost < best_hyp.truncated_cost);
            if (better) {
                best_hyp = std::move(cand);
            }
        }
    }

    // Also evaluate the full-set decoupled non-holonomic solution as a candidate hypothesis.
    if (const std::optional<geometry::Pose2d> full_pose =
            solve_nonholonomic_se2(correspondences, {}, config)) {
        ConsensusHypothesis full_cand = score_pose_hypothesis(
            correspondences,
            *full_pose,
            config
        );
        const bool better =
            (full_cand.inliers.size() > best_hyp.inliers.size()) ||
            (full_cand.inliers.size() == best_hyp.inliers.size() &&
             full_cand.truncated_cost < best_hyp.truncated_cost);
        if (better) {
            best_hyp = std::move(full_cand);
        }
    }

    return best_hyp;
}

// Computes the spatial RMS spread of inlier observations around their centroid:
// $$ s = \sqrt{\frac{1}{|I|} \sum_{i \in I} \|\mathbf{p}_i - \bar{\mathbf{p}}\|_2^2} $$
[[nodiscard]] utils::Length compute_inlier_spatial_spread(
    const std::vector<ConeCorrespondence>& correspondences,
    const std::vector<size_t>& inliers
) noexcept {
    if (inliers.size() < 2) {
        return utils::length(0.0);
    }

    Eigen::Vector2d centroid = Eigen::Vector2d::Zero();
    for (size_t idx : inliers) {
        centroid += utils::siValue(correspondences[idx].curr_observation.position);
    }
    centroid /= static_cast<double>(inliers.size());

    double sum_sq_dist = 0.0;
    for (size_t idx : inliers) {
        const Eigen::Vector2d diff =
            utils::siValue(correspondences[idx].curr_observation.position) - centroid;
        sum_sq_dist += diff.squaredNorm();
    }

    const double rms_spread_m =
        std::sqrt(sum_sq_dist / static_cast<double>(inliers.size()));
    return utils::length(rms_spread_m);
}

// Computes shared calibration/chassis covariance floor so $N$ correlated measurements in the same frame
// do not artificially shrink pose uncertainty to zero as $1/N$.
[[nodiscard]] Eigen::Matrix3d compute_shared_calibration_covariance(
    const geometry::Pose2d& relative_pose,
    const RegistrationConfig& config
) noexcept {
    const Eigen::Vector2d disp_m = utils::siValue(relative_pose.translation);
    const double step_norm_m = disp_m.norm();
    const double trans_floor_m = utils::siValue(config.shared_trans_floor_sigma);
    const double yaw_floor_rad = utils::siValue(config.shared_yaw_floor_sigma);

    const double sigma_x = std::hypot(
        trans_floor_m,
        config.shared_trans_fraction_sigma * std::abs(disp_m.x())
    );
    const double sigma_y = std::hypot(
        trans_floor_m,
        config.shared_trans_fraction_sigma * std::max(0.25 * step_norm_m, std::abs(disp_m.y()))
    );
    const double sigma_psi = std::hypot(
        yaw_floor_rad,
        config.shared_trans_fraction_sigma * std::abs(utils::siValue(relative_pose.yaw))
    );

    Eigen::Matrix3d shared_cov = Eigen::Matrix3d::Zero();
    shared_cov(0, 0) = sigma_x * sigma_x;
    shared_cov(1, 1) = sigma_y * sigma_y;
    shared_cov(2, 2) = sigma_psi * sigma_psi;
    return shared_cov;
}

} // namespace

const char* registration_status_to_label(RegistrationStatus status) noexcept {
    switch (status) {
        case RegistrationStatus::Success:
            return "OK";
        case RegistrationStatus::WeakGeometry:
            return "WEAK_GEOM";
        case RegistrationStatus::InsufficientCorrespondences:
            return "TOO_FEW";
        case RegistrationStatus::DegenerateGeometry:
            return "DEGENERATE";
        case RegistrationStatus::OutlierDominated:
            return "OUTLIERS";
        case RegistrationStatus::UnrealisticMotion:
            return "UNREALISTIC";
    }
    return "TOO_FEW";
}

ExtractedCorrespondences extract_correspondences(
    const std::vector<tracking::ConeTrack>& tracks,
    const RegistrationConfig& config
) {
    ExtractedCorrespondences result;
    result.correspondences.reserve(tracks.size());

    for (const tracking::ConeTrack& track : tracks) {
        // Require consecutive-frame observation match (missed_frames == 0 and valid previous observation).
        if (track.missed_frames > 0 || !track.prev_matched_observation.has_value()) {
            continue;
        }
        // Only use Confirmed tracks or Tentative tracks with at least 2 consecutive matches.
        if (track.state == tracking::TrackState::Lost || track.consecutive_hits < 2) {
            continue;
        }

        const mapping::LocalConeObservation& prev_obs = *track.prev_matched_observation;
        const mapping::LocalConeObservation& curr_obs = track.latest_observation;

        // Reject near-horizon projections or observations with excessive depth variance.
        if (is_near_horizon_or_unreliable(prev_obs, config) ||
            is_near_horizon_or_unreliable(curr_obs, config)) {
            ++result.near_horizon_rejected_count;
            continue;
        }

        ConeCorrespondence corr{
            .track_id = track.id,
            .track_state = track.state,
            .prev_observation = prev_obs,
            .curr_observation = curr_obs,
            .weight = 1.0
        };
        const DecoupledVariances vars = compute_decoupled_variances(corr, config);
        const double state_factor = (track.state == tracking::TrackState::Confirmed)
            ? 1.0
            : config.tentative_track_weight;
        corr.weight =
            state_factor / std::max(1.0e-4, vars.var_x_m2 + vars.var_y_m2);

        result.correspondences.push_back(std::move(corr));
    }

    return result;
}

std::optional<geometry::Pose2d> solve_kabsch_se2(
    const std::vector<ConeCorrespondence>& correspondences,
    const std::vector<size_t>& subset_indices
) {
    const std::vector<size_t> active_indices =
        resolve_active_indices(correspondences.size(), subset_indices);
    if (!has_nondegenerate_point_spread(correspondences, active_indices)) {
        return std::nullopt;
    }

    // 1. Compute weighted centroids $\bar{\mathbf{p}}$ (current frame) and $\bar{\mathbf{q}}$ (previous frame).
    double weight_sum = 0.0;
    Eigen::Vector2d mean_p = Eigen::Vector2d::Zero();
    Eigen::Vector2d mean_q = Eigen::Vector2d::Zero();

    for (size_t idx : active_indices) {
        const ConeCorrespondence& c = correspondences[idx];
        const double w = std::max(1.0e-9, c.weight);
        mean_p += w * utils::siValue(c.curr_observation.position);
        mean_q += w * utils::siValue(c.prev_observation.position);
        weight_sum += w;
    }
    if (weight_sum <= 1.0e-12) {
        return std::nullopt;
    }
    mean_p /= weight_sum;
    mean_q /= weight_sum;

    // 2. Accumulate $2 \times 2$ cross-covariance matrix $H = \sum_i w_i (\mathbf{p}_i - \bar{\mathbf{p}})(\mathbf{q}_i - \bar{\mathbf{q}})^\top$.
    Eigen::Matrix2d h_cov = Eigen::Matrix2d::Zero();
    for (size_t idx : active_indices) {
        const ConeCorrespondence& c = correspondences[idx];
        const double w = std::max(1.0e-9, c.weight);
        const Eigen::Vector2d dp = utils::siValue(c.curr_observation.position) - mean_p;
        const Eigen::Vector2d dq = utils::siValue(c.prev_observation.position) - mean_q;
        h_cov += w * (dp * dq.transpose());
    }

    // 3. Compute SVD $H = U \Sigma V^\top$ and enforce proper rotation $\det(R) = +1$.
    const Eigen::JacobiSVD<Eigen::Matrix2d> svd(
        h_cov,
        Eigen::ComputeFullU | Eigen::ComputeFullV
    );
    const Eigen::Matrix2d u_mat = svd.matrixU();
    const Eigen::Matrix2d v_mat = svd.matrixV();

    Eigen::Matrix2d d_mat = Eigen::Matrix2d::Identity();
    if ((v_mat * u_mat.transpose()).determinant() < 0.0) {
        d_mat(1, 1) = -1.0;
    }

    const Eigen::Matrix2d r_mat = v_mat * d_mat * u_mat.transpose();
    const double delta_yaw_rad = std::atan2(r_mat(1, 0), r_mat(0, 0));
    const Eigen::Vector2d delta_t = mean_q - r_mat * mean_p;

    return geometry::Pose2d{
        .translation = utils::pos2d(delta_t),
        .yaw = geometry::wrap_angle(utils::angle(delta_yaw_rad))
    };
}

std::optional<geometry::Pose2d> solve_nonholonomic_se2(
    const std::vector<ConeCorrespondence>& correspondences,
    const std::vector<size_t>& subset_indices,
    const RegistrationConfig& config
) {
    const std::vector<size_t> active_indices =
        resolve_active_indices(correspondences.size(), subset_indices);
    if (!has_nondegenerate_point_spread(correspondences, active_indices)) {
        return std::nullopt;
    }

    // Precompute decoupled variances once per active correspondence.
    struct WeightedSample {
        Eigen::Vector2d p_m{};
        Eigen::Vector2d q_m{};
        double w_x{1.0};
        double w_y{1.0};
        double mean_x_m{1.0};
    };
    std::vector<WeightedSample> samples;
    samples.reserve(active_indices.size());

    // 1. Estimate yaw step $\Delta\psi$ from decoupled lateral displacements $q_{i,y} - p_{i,y} \approx \bar{x}_i\,\Delta\psi$:
    // $$ \Delta\psi = \frac{\sum_{i} w_{y,i}\,\bar{x}_i\,(q_{i,y} - p_{i,y})}{\sum_{i} w_{y,i}\,\bar{x}_i^2} $$
    double sum_wy_xx = 0.0;
    double sum_wy_xy = 0.0;

    for (size_t idx : active_indices) {
        const ConeCorrespondence& c = correspondences[idx];
        const Eigen::Vector2d p_m = utils::siValue(c.curr_observation.position);
        const Eigen::Vector2d q_m = utils::siValue(c.prev_observation.position);
        const DecoupledVariances vars = compute_decoupled_variances(c, config);
        const double state_factor = (c.track_state == tracking::TrackState::Confirmed)
            ? 1.0
            : config.tentative_track_weight;
        const double w_x = state_factor / vars.var_x_m2;
        const double w_y = state_factor / vars.var_y_m2;

        sum_wy_xx += w_y * vars.mean_x_m * vars.mean_x_m;
        sum_wy_xy += w_y * vars.mean_x_m * (q_m.y() - p_m.y());
        samples.push_back(WeightedSample{
            .p_m = p_m,
            .q_m = q_m,
            .w_x = w_x,
            .w_y = w_y,
            .mean_x_m = vars.mean_x_m
        });
    }
    if (sum_wy_xx <= 1.0e-12) {
        return std::nullopt;
    }

    double delta_yaw_rad = sum_wy_xy / sum_wy_xx;
    double cs = std::cos(delta_yaw_rad);
    double sn = std::sin(delta_yaw_rad);

    // 2. Estimate forward displacement $\Delta x$ from rotation-compensated longitudinal shifts:
    // $$ \Delta x = \frac{\sum_{i} w_{x,i}\,\bigl(q_{i,x} - (p_{i,x}\cos\Delta\psi - p_{i,y}\sin\Delta\psi)\bigr)}{\sum_{i} w_{x,i}} $$
    double sum_wx = 0.0;
    double sum_wx_dx = 0.0;
    for (const WeightedSample& s : samples) {
        const double rotated_px = cs * s.p_m.x() - sn * s.p_m.y();
        sum_wx += s.w_x;
        sum_wx_dx += s.w_x * (s.q_m.x() - rotated_px);
    }
    if (sum_wx <= 1.0e-12) {
        return std::nullopt;
    }

    double delta_x_m = sum_wx_dx / sum_wx;

    // 3. Perform one Gauss-Newton correction on $(\Delta\psi, \Delta x)$ accounting for circular-arc
    // lateral displacement $\Delta y = \frac{1}{2}\Delta x\Delta\psi$ and exact trigonometric lever arms.
    double sum_wy_ll = 0.0;
    double sum_wy_lr = 0.0;
    for (const WeightedSample& s : samples) {
        const double lever_m = cs * s.p_m.x() - sn * s.p_m.y() + 0.5 * delta_x_m;
        const double pred_y_m =
            sn * s.p_m.x() + cs * s.p_m.y() + 0.5 * delta_x_m * delta_yaw_rad;
        sum_wy_ll += s.w_y * lever_m * lever_m;
        sum_wy_lr += s.w_y * lever_m * (s.q_m.y() - pred_y_m);
    }
    if (sum_wy_ll > 1.0e-12) {
        delta_yaw_rad += sum_wy_lr / sum_wy_ll;
        cs = std::cos(delta_yaw_rad);
        sn = std::sin(delta_yaw_rad);

        sum_wx_dx = 0.0;
        for (const WeightedSample& s : samples) {
            const double rotated_px = cs * s.p_m.x() - sn * s.p_m.y();
            sum_wx_dx += s.w_x * (s.q_m.x() - rotated_px);
        }
        delta_x_m = sum_wx_dx / sum_wx;
    }

    const double delta_y_m = 0.5 * delta_x_m * delta_yaw_rad;

    return geometry::Pose2d{
        .translation = utils::pos2d(delta_x_m, delta_y_m),
        .yaw = geometry::wrap_angle(utils::angle(delta_yaw_rad))
    };
}

Se2ResidualEvaluation evaluate_se2_residual_and_jacobian(
    const ConeCorrespondence& corr,
    const geometry::Pose2d& relative_pose,
    const RegistrationConfig& config
) noexcept {
    const Eigen::Vector2d p_m = utils::siValue(corr.curr_observation.position);
    const Eigen::Vector2d q_m = utils::siValue(corr.prev_observation.position);
    const Eigen::Vector2d t_m = utils::siValue(relative_pose.translation);
    const double yaw_rad = utils::siValue(relative_pose.yaw);

    const double c = std::cos(yaw_rad);
    const double s = std::sin(yaw_rad);
    Eigen::Matrix2d r_mat;
    r_mat << c, -s,
             s,  c;

    // Residual $\mathbf{r}_i = R(\Delta\psi)\,\mathbf{p}_i + \Delta\mathbf{t} - \mathbf{q}_i$.
    const Eigen::Vector2d residual_m = r_mat * p_m + t_m - q_m;

    // Decoupled vehicle-frame covariance $S_i = \text{diag}(\sigma_{x,i}^2, \sigma_{y,i}^2)$ avoiding
    // off-diagonal radial-depth projection bias on wide-angle camera bearings.
    const DecoupledVariances vars = compute_decoupled_variances(corr, config);
    Eigen::Matrix2d s_cov = Eigen::Matrix2d::Zero();
    s_cov(0, 0) = vars.var_x_m2;
    s_cov(1, 1) = vars.var_y_m2;

    Eigen::Matrix2d s_inv = Eigen::Matrix2d::Zero();
    s_inv(0, 0) = 1.0 / vars.var_x_m2;
    s_inv(1, 1) = 1.0 / vars.var_y_m2;

    // Analytical Jacobian $J_i = \frac{\partial \mathbf{r}_i}{\partial (\Delta x, \Delta y, \Delta\psi)}$:
    // $$ J_i = \begin{bmatrix} 1 & 0 & -p_{i,x}\sin\Delta\psi - p_{i,y}\cos\Delta\psi \\ 0 & 1 & p_{i,x}\cos\Delta\psi - p_{i,y}\sin\Delta\psi \end{bmatrix} $$
    Eigen::Matrix<double, 2, 3> jacobian;
    jacobian << 1.0, 0.0, -p_m.x() * s - p_m.y() * c,
                0.0, 1.0,  p_m.x() * c - p_m.y() * s;

    const double d2 = residual_m.transpose() * s_inv * residual_m;
    const double d_maha = std::sqrt(std::max(0.0, d2));

    return Se2ResidualEvaluation{
        .residual_m = residual_m,
        .combined_covariance_m2 = s_cov,
        .information_inv_m2 = s_inv,
        .jacobian = jacobian,
        .mahalanobis_distance = d_maha
    };
}

geometry::Pose2d refine_weighted_se2(
    const std::vector<ConeCorrespondence>& correspondences,
    const std::vector<size_t>& initial_inliers,
    const geometry::Pose2d& initial_pose,
    const RegistrationConfig& config
) {
    if (correspondences.size() < 2) {
        return initial_pose;
    }

    std::vector<size_t> active_indices = initial_inliers;
    if (active_indices.size() < 2) {
        active_indices.resize(correspondences.size());
        std::iota(active_indices.begin(), active_indices.end(), 0);
    }

    // Evaluates total Huber loss over the correspondence set plus the non-holonomic circular-arc constraint.
    auto compute_total_cost = [&](const geometry::Pose2d& pose) -> double {
        double cost = 0.0;
        const double delta = config.huber_threshold;
        for (size_t idx : active_indices) {
            const Se2ResidualEvaluation eval = evaluate_se2_residual_and_jacobian(
                correspondences[idx],
                pose,
                config
            );
            const double d = eval.mahalanobis_distance;
            if (d <= delta) {
                cost += 0.5 * d * d;
            } else {
                cost += delta * (d - 0.5 * delta);
            }
        }
        const NonHolonomicConstraintEval nh =
            evaluate_nonholonomic_constraint(pose, config);
        cost += 0.5 * nh.information_inv_m2 * nh.residual_m * nh.residual_m;
        return cost;
    };

    geometry::Pose2d current_pose = initial_pose;
    double current_cost = compute_total_cost(current_pose);
    double damping = config.lm_initial_damping;

    for (uint32_t iter = 0; iter < config.max_iterations; ++iter) {
        Eigen::Matrix3d h_mat = Eigen::Matrix3d::Zero();
        Eigen::Vector3d g_vec = Eigen::Vector3d::Zero();

        for (size_t idx : active_indices) {
            const Se2ResidualEvaluation eval = evaluate_se2_residual_and_jacobian(
                correspondences[idx],
                current_pose,
                config
            );
            const double gamma =
                huber_weight(eval.mahalanobis_distance, config.huber_threshold);
            const Eigen::Matrix<double, 3, 2> jt_sinv =
                gamma * eval.jacobian.transpose() * eval.information_inv_m2;

            h_mat += jt_sinv * eval.jacobian;
            g_vec += jt_sinv * eval.residual_m;
        }

        // Add non-holonomic circular-arc constraint $r_{\text{nh}} = \Delta y - \frac{1}{2}\Delta x\Delta\psi$.
        const NonHolonomicConstraintEval nh =
            evaluate_nonholonomic_constraint(current_pose, config);
        h_mat += nh.information_inv_m2 * (nh.jacobian * nh.jacobian.transpose());
        g_vec += nh.information_inv_m2 * nh.jacobian * nh.residual_m;

        Eigen::Matrix3d damped_h = h_mat;
        for (int32_t k = 0; k < 3; ++k) {
            damped_h(k, k) += damping * std::max(1.0, h_mat(k, k));
        }

        const Eigen::FullPivLU<Eigen::Matrix3d> lu(damped_h);
        if (!lu.isInvertible()) {
            break;
        }

        const Eigen::Vector3d step = lu.solve(-g_vec);
        if (!step.allFinite() || step.norm() < config.convergence_step_tol) {
            break;
        }

        const geometry::Pose2d candidate_pose = current_pose.plus(step);
        const double candidate_cost = compute_total_cost(candidate_pose);
        if (candidate_cost < current_cost) {
            current_pose = candidate_pose;
            current_cost = candidate_cost;
            damping = std::max(1.0e-7, damping * 0.5);
        } else {
            damping = std::min(1.0e4, damping * 4.0);
        }
    }

    return current_pose;
}

RegistrationResult estimate_relative_pose(
    const std::vector<ConeCorrespondence>& correspondences,
    utils::Duration dt,
    const RegistrationConfig& config,
    size_t near_horizon_rejected_count
) {
    RegistrationResult result;
    result.candidate_count = correspondences.size();
    result.near_horizon_rejected_count = near_horizon_rejected_count;

    if (correspondences.size() < config.min_inliers) {
        result.status = RegistrationStatus::InsufficientCorrespondences;
        result.outlier_count = correspondences.size();
        return result;
    }

    // 1. Run 2-point minimal subset consensus to reject outlier correspondences.
    const ConsensusHypothesis consensus =
        find_consensus_inliers(correspondences, config);
    if (consensus.inliers.size() < config.min_inliers) {
        result.status = (correspondences.size() >= config.min_inliers)
            ? RegistrationStatus::OutlierDominated
            : RegistrationStatus::InsufficientCorrespondences;
        result.outlier_count = correspondences.size();
        return result;
    }

    // 2. Fit closed-form decoupled non-holonomic SE(2) initial estimate on the consensus inlier set.
    const std::optional<geometry::Pose2d> initial_pose =
        solve_nonholonomic_se2(correspondences, consensus.inliers, config);
    if (!initial_pose.has_value()) {
        result.status = RegistrationStatus::DegenerateGeometry;
        result.outlier_count = correspondences.size();
        return result;
    }

    // 3. Refine using decoupled anisotropic observation covariances, Huber loss, and non-holonomic constraint.
    const geometry::Pose2d refined_pose = refine_weighted_se2(
        correspondences,
        consensus.inliers,
        *initial_pose,
        config
    );

    // 4. Classify final inliers vs. outliers and assemble the post-fit Fisher information matrix.
    std::vector<size_t> final_inliers;
    final_inliers.reserve(correspondences.size());
    result.inlier_track_ids.reserve(correspondences.size());

    Eigen::Matrix3d cone_info_matrix = Eigen::Matrix3d::Zero();
    double sum_sq_residual_m2 = 0.0;

    for (size_t i = 0; i < correspondences.size(); ++i) {
        const Se2ResidualEvaluation eval = evaluate_se2_residual_and_jacobian(
            correspondences[i],
            refined_pose,
            config
        );
        if (eval.mahalanobis_distance <= config.inlier_mahalanobis_gate) {
            final_inliers.push_back(i);
            result.inlier_track_ids.push_back(correspondences[i].track_id);
            sum_sq_residual_m2 += eval.residual_m.squaredNorm();

            const double gamma =
                huber_weight(eval.mahalanobis_distance, config.huber_threshold);
            cone_info_matrix +=
                gamma * eval.jacobian.transpose() * eval.information_inv_m2 * eval.jacobian;
        }
    }

    result.inlier_count = final_inliers.size();
    result.outlier_count = correspondences.size() - final_inliers.size();
    result.relative_pose = refined_pose;

    if (final_inliers.size() < config.min_inliers) {
        result.status = RegistrationStatus::InsufficientCorrespondences;
        return result;
    }

    // 5. Reject outlier-dominated frames when candidate count is >= 4.
    const double inlier_ratio =
        static_cast<double>(final_inliers.size()) /
        static_cast<double>(correspondences.size());
    if (correspondences.size() >= 4 && inlier_ratio < config.min_inlier_ratio) {
        result.status = RegistrationStatus::OutlierDominated;
        return result;
    }

    result.rms_residual = utils::length(
        std::sqrt(sum_sq_residual_m2 / static_cast<double>(final_inliers.size()))
    );
    result.spatial_spread =
        compute_inlier_spatial_spread(correspondences, final_inliers);

    // 6. Check spatial spread, cone observation observability, and normalized information matrix conditioning.
    if (result.spatial_spread < config.min_spatial_spread) {
        result.status = RegistrationStatus::DegenerateGeometry;
        return result;
    }
    if (cone_info_matrix(0, 0) <= 1.0e-6 ||
        cone_info_matrix(1, 1) <= 1.0e-6 ||
        cone_info_matrix(2, 2) <= 1.0e-6) {
        result.status = RegistrationStatus::DegenerateGeometry;
        return result;
    }

    const NonHolonomicConstraintEval nh =
        evaluate_nonholonomic_constraint(refined_pose, config);
    const Eigen::Matrix3d full_info_matrix =
        cone_info_matrix + nh.information_inv_m2 * (nh.jacobian * nh.jacobian.transpose());

    // Scale the non-holonomic constraint to the cone lateral information scale when evaluating geometric conditioning.
    const double balanced_nh_weight =
        std::min(nh.information_inv_m2, std::max(1.0, cone_info_matrix(1, 1)));
    const Eigen::Matrix3d cond_info_matrix =
        cone_info_matrix + balanced_nh_weight * (nh.jacobian * nh.jacobian.transpose());

    const double char_length_m =
        std::max(1.0, utils::siValue(result.spatial_spread));
    const Eigen::Vector3d scale_diag(1.0, 1.0, 1.0 / char_length_m);
    const Eigen::Matrix3d scaled_info =
        scale_diag.asDiagonal() * cond_info_matrix * scale_diag.asDiagonal();

    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_solver(
        scaled_info,
        Eigen::EigenvaluesOnly
    );
    if (eig_solver.info() != Eigen::Success) {
        result.status = RegistrationStatus::DegenerateGeometry;
        return result;
    }

    const Eigen::Vector3d evals = eig_solver.eigenvalues();
    if (evals(0) <= 1.0e-6) {
        result.status = RegistrationStatus::DegenerateGeometry;
        return result;
    }
    result.condition_number = evals(2) / evals(0);
    if (result.condition_number > config.max_condition_number) {
        result.status = RegistrationStatus::DegenerateGeometry;
        return result;
    }

    // 7. Invert full constrained information matrix and add shared calibration covariance floor.
    const Eigen::FullPivLU<Eigen::Matrix3d> info_lu(full_info_matrix);
    if (!info_lu.isInvertible()) {
        result.status = RegistrationStatus::DegenerateGeometry;
        return result;
    }
    result.covariance =
        info_lu.inverse() +
        compute_shared_calibration_covariance(refined_pose, config);

    // 8. Check physical plausibility of translation speed and yaw rate over dt.
    const double dt_s = std::max(1.0e-3, utils::siValue(dt));
    const utils::Speed step_speed = utils::norm(refined_pose.translation) / dt;
    const utils::AngularSpeed step_yaw_rate =
        utils::angle(std::abs(utils::siValue(refined_pose.yaw))) / dt;
    if (dt_s > 0.0 &&
        (step_speed > config.max_plausible_speed ||
         step_yaw_rate > config.max_plausible_yaw_rate)) {
        result.status = RegistrationStatus::UnrealisticMotion;
        return result;
    }

    // 9. Classify as Success vs. WeakGeometry (e.g. minimal 2-cone update or elevated condition number).
    const bool is_weak =
        (final_inliers.size() < config.min_well_constrained_inliers) ||
        (result.condition_number > config.weak_condition_number);
    result.status = is_weak
        ? RegistrationStatus::WeakGeometry
        : RegistrationStatus::Success;

    return result;
}

} // namespace odometry

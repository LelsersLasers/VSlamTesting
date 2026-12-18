#include "odometry/se2_refinement.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include <Eigen/LU>

#include "utils/robust_math.hpp"

namespace odometry {

namespace {

[[nodiscard]] double correspondence_mean_depth_m(
    const ConeCorrespondence& corr,
    const PitchDecouplingConfig& pitch_cfg
) noexcept {
    const Eigen::Vector2d p_m = utils::siValue(corr.curr_observation.position);
    const Eigen::Vector2d q_m = utils::siValue(corr.prev_observation.position);
    const double min_depth_m =
        std::max(0.1, utils::siValue(pitch_cfg.pitch_decoupling_min_depth));
    return std::max(min_depth_m, 0.5 * (p_m.x() + q_m.x()));
}

} // namespace

Se2ResidualEvaluation evaluate_se2_residual_and_jacobian(
    const ConeCorrespondence& corr,
    const geometry::Pose2d& relative_pose,
    const camera::ConeNoiseModelConfig& noise_model
) noexcept {
    const Eigen::Vector2d q_m = utils::siValue(corr.prev_observation.position);

    Eigen::Matrix<double, 2, 3> jacobian = Eigen::Matrix<double, 2, 3>::Zero();
    Eigen::Matrix2d jacobian_pt = Eigen::Matrix2d::Identity();
    const utils::Position2d transformed = geometry::transform_point_with_jacobians(
        relative_pose,
        corr.curr_observation.position,
        jacobian,
        jacobian_pt
    );

    // Residual $\mathbf{r}_i = R(\Delta\psi)\,\mathbf{p}_i + \Delta\mathbf{t} - \mathbf{q}_i$.
    const Eigen::Vector2d residual_m = utils::siValue(transformed) - q_m;

    // Decoupled vehicle-frame covariance $S_i = \text{diag}(\sigma_{x,i}^2, \sigma_{y,i}^2)$ avoiding
    // off-diagonal radial-depth projection bias on wide-angle camera bearings.
    const DecoupledVariances vars = compute_decoupled_variances(corr, noise_model);
    Eigen::Matrix2d s_cov = Eigen::Matrix2d::Zero();
    s_cov(0, 0) = vars.var_x_m2;
    s_cov(1, 1) = vars.var_y_m2;

    Eigen::Matrix2d s_inv = Eigen::Matrix2d::Zero();
    s_inv(0, 0) = 1.0 / vars.var_x_m2;
    s_inv(1, 1) = 1.0 / vars.var_y_m2;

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

Se2ResidualEvaluation evaluate_pitch_compensated_residual(
    const ConeCorrespondence& corr,
    const geometry::Pose2d& relative_pose,
    double pitch_beta_per_m,
    const camera::ConeNoiseModelConfig& noise_model,
    const PitchDecouplingConfig& pitch_cfg
) noexcept {
    Se2ResidualEvaluation eval =
        evaluate_se2_residual_and_jacobian(corr, relative_pose, noise_model);
    if (std::abs(pitch_beta_per_m) > 1.0e-9) {
        const double xm = correspondence_mean_depth_m(corr, pitch_cfg);
        eval.residual_m.x() += pitch_beta_per_m * xm * xm;
        const double d2 =
            eval.residual_m.transpose() * eval.information_inv_m2 * eval.residual_m;
        eval.mahalanobis_distance = std::sqrt(std::max(0.0, d2));
    }
    return eval;
}

NonHolonomicConstraintEval evaluate_nonholonomic_constraint(
    const geometry::Pose2d& relative_pose,
    const LmSolverConfig& solver_cfg
) noexcept {
    const double dx_m = utils::siValue(relative_pose.x());
    const double dy_m = utils::siValue(relative_pose.y());
    const double dpsi_rad = utils::siValue(relative_pose.yaw);
    const double sigma_nh_m = std::max(
        1.0e-4,
        utils::siValue(solver_cfg.nonholonomic_lateral_sigma)
    );

    Eigen::Vector3d jacobian = Eigen::Vector3d::Zero();
    const double residual_m = geometry::planar_arc_lateral_defect(
        dx_m,
        dy_m,
        dpsi_rad,
        &jacobian
    );
    return NonHolonomicConstraintEval{
        .residual_m = residual_m,
        .jacobian = jacobian,
        .information_inv_m2 = 1.0 / (sigma_nh_m * sigma_nh_m)
    };
}

PitchDecoupledLongitudinal solve_pitch_decoupled_longitudinal(
    std::span<const ConeCorrespondence> correspondences,
    std::span<const size_t> active_indices,
    double delta_yaw_rad,
    double tentative_track_weight,
    const camera::ConeNoiseModelConfig& noise_model,
    const PitchDecouplingConfig& pitch_cfg
) noexcept {
    const double cs = std::cos(delta_yaw_rad);
    const double sn = std::sin(delta_yaw_rad);
    const double depth_scale_m =
        std::max(1.0, utils::siValue(pitch_cfg.longitudinal_depth_scale));
    const double depth_scale_sq = depth_scale_m * depth_scale_m;
    const double floor_x_m = std::max(1.0e-3, utils::siValue(noise_model.longitudinal_sigma_floor));

    struct LongitudinalSample {
        double x_m{1.5};
        double x2_m2{2.25};
        double dx_i_m{0.0};
        double w_base{1.0};
    };
    std::vector<LongitudinalSample> samples;
    samples.reserve(active_indices.size());

    double min_x_m = std::numeric_limits<double>::infinity();
    double max_x_m = 0.0;

    for (size_t idx : active_indices) {
        const ConeCorrespondence& c = correspondences[idx];
        const Eigen::Vector2d p_m = utils::siValue(c.curr_observation.position);
        const Eigen::Vector2d q_m = utils::siValue(c.prev_observation.position);
        const double state_factor = (c.track_state == tracking::TrackState::Confirmed)
            ? 1.0
            : tentative_track_weight;

        const double xm = correspondence_mean_depth_m(c, pitch_cfg);
        const double x2 = xm * xm;
        const double dx_i = q_m.x() - (cs * p_m.x() - sn * p_m.y());

        // Pixel quantization and range projection noise scale quadratically with depth:
        // $\sigma_{\text{range}}(\bar{x}) = s_{\text{depth}}\,\sigma_{x,\text{floor}}\,(1 + \bar{x}^2 / x_0^2)$.
        const double sigma_range_m =
            pitch_cfg.pitch_decoupling_depth_noise_scale * floor_x_m * (1.0 + x2 / depth_scale_sq);
        const double w_base = state_factor / (sigma_range_m * sigma_range_m);

        samples.push_back(LongitudinalSample{
            .x_m = xm,
            .x2_m2 = x2,
            .dx_i_m = dx_i,
            .w_base = w_base
        });
        min_x_m = std::min(min_x_m, xm);
        max_x_m = std::max(max_x_m, xm);
    }

    if (samples.empty()) {
        return {};
    }

    double sw = 0.0;
    double sw_dx = 0.0;
    for (const LongitudinalSample& s : samples) {
        sw += s.w_base;
        sw_dx += s.w_base * s.dx_i_m;
    }
    if (sw <= 1.0e-12) {
        return {};
    }

    double dx_est = sw_dx / sw;
    double beta_est = 0.0;

    const double min_span_m = utils::siValue(pitch_cfg.min_pitch_decoupling_depth_span);
    const double sigma_beta = utils::siValue(pitch_cfg.pitch_coupling_sigma);
    const double huber_m =
        std::max(1.0e-3, utils::siValue(pitch_cfg.pitch_decoupling_huber_threshold));

    if (samples.size() >= pitch_cfg.pitch_decoupling_min_correspondences &&
        (max_x_m - min_x_m) >= min_span_m &&
        sigma_beta > 0.0) {
        const double prior_info = 1.0 / (sigma_beta * sigma_beta);
        for (uint32_t iter = 0; iter < pitch_cfg.pitch_decoupling_irls_iterations; ++iter) {
            double a00 = 0.0;
            double a01 = 0.0;
            double a11 = prior_info;
            double b0 = 0.0;
            double b1 = 0.0;

            for (const LongitudinalSample& s : samples) {
                const double pred = dx_est + beta_est * s.x2_m2;
                const double res = s.dx_i_m - pred;
                const double w = s.w_base * utils::huber_weight(res, huber_m);

                a00 += w;
                a01 += w * s.x2_m2;
                a11 += w * s.x2_m2 * s.x2_m2;
                b0 += w * s.dx_i_m;
                b1 += w * s.x2_m2 * s.dx_i_m;
            }

            const double det = a00 * a11 - a01 * a01;
            if (det > 1.0e-12) {
                dx_est = (a11 * b0 - a01 * b1) / det;
                beta_est = (a00 * b1 - a01 * b0) / det;
            }
        }
    }

    return PitchDecoupledLongitudinal{
        .delta_x_m = dx_est,
        .pitch_beta_per_m = beta_est
    };
}

double compute_se2_huber_cost(
    std::span<const ConeCorrespondence> correspondences,
    std::span<const size_t> active_indices,
    const geometry::Pose2d& pose,
    double pitch_beta_per_m,
    double tentative_track_weight,
    const camera::ConeNoiseModelConfig& noise_model,
    const PitchDecouplingConfig& pitch_cfg,
    const LmSolverConfig& solver_cfg
) noexcept {
    double cost = 0.0;
    const double delta = solver_cfg.huber_threshold;
    for (size_t idx : active_indices) {
        const double w_track =
            (correspondences[idx].track_state == tracking::TrackState::Tentative)
                ? tentative_track_weight
                : 1.0;
        const Se2ResidualEvaluation eval = evaluate_pitch_compensated_residual(
            correspondences[idx],
            pose,
            pitch_beta_per_m,
            noise_model,
            pitch_cfg
        );
        cost += w_track * utils::huber_loss(eval.mahalanobis_distance, delta);
    }
    const NonHolonomicConstraintEval nh =
        evaluate_nonholonomic_constraint(pose, solver_cfg);
    cost += 0.5 * nh.information_inv_m2 * nh.residual_m * nh.residual_m;
    return cost;
}

Se2NormalEquations accumulate_se2_normal_equations(
    std::span<const ConeCorrespondence> correspondences,
    std::span<const size_t> active_indices,
    const geometry::Pose2d& pose,
    double pitch_beta_per_m,
    bool include_nonholonomic_constraint,
    double tentative_track_weight,
    const camera::ConeNoiseModelConfig& noise_model,
    const PitchDecouplingConfig& pitch_cfg,
    const LmSolverConfig& solver_cfg
) noexcept {
    Se2NormalEquations out;
    out.min_depth_m = std::numeric_limits<double>::infinity();
    out.max_depth_m = -std::numeric_limits<double>::infinity();

    for (size_t idx : active_indices) {
        const ConeCorrespondence& corr = correspondences[idx];
        const Se2ResidualEvaluation eval = evaluate_pitch_compensated_residual(
            corr,
            pose,
            pitch_beta_per_m,
            noise_model,
            pitch_cfg
        );
        const double w_track =
            (corr.track_state == tracking::TrackState::Tentative)
                ? tentative_track_weight
                : 1.0;
        const double gamma =
            w_track * utils::huber_weight(eval.mahalanobis_distance, solver_cfg.huber_threshold);
        const Eigen::Matrix<double, 3, 2> jt_sinv =
            gamma * eval.jacobian.transpose() * eval.information_inv_m2;

        out.hessian += jt_sinv * eval.jacobian;
        out.gradient += jt_sinv * eval.residual_m;
        out.sum_sq_residual_m2 += eval.residual_m.squaredNorm();

        const double xm = correspondence_mean_depth_m(corr, pitch_cfg);
        out.min_depth_m = std::min(out.min_depth_m, xm);
        out.max_depth_m = std::max(out.max_depth_m, xm);
        const Eigen::Vector2d j_beta(xm * xm, 0.0);
        out.pose_pitch_cross_info += jt_sinv * j_beta;
        out.pitch_self_info +=
            gamma * (j_beta.transpose() * eval.information_inv_m2 * j_beta)(0, 0);
    }

    if (include_nonholonomic_constraint) {
        const NonHolonomicConstraintEval nh =
            evaluate_nonholonomic_constraint(pose, solver_cfg);
        out.hessian += nh.information_inv_m2 * (nh.jacobian * nh.jacobian.transpose());
        out.gradient += nh.information_inv_m2 * nh.jacobian * nh.residual_m;
    }

    return out;
}

RefinedSe2Estimate refine_weighted_se2_with_pitch(
    std::span<const ConeCorrespondence> correspondences,
    std::span<const size_t> initial_inliers,
    const geometry::Pose2d& initial_pose,
    double tentative_track_weight,
    const camera::ConeNoiseModelConfig& noise_model,
    const PitchDecouplingConfig& pitch_cfg,
    const LmSolverConfig& solver_cfg
) {
    if (correspondences.size() < 2) {
        return RefinedSe2Estimate{.pose = initial_pose, .pitch_beta_per_m = 0.0};
    }

    std::vector<size_t> active_indices(initial_inliers.begin(), initial_inliers.end());
    if (active_indices.size() < 2) {
        active_indices.resize(correspondences.size());
        std::iota(active_indices.begin(), active_indices.end(), 0);
    }

    geometry::Pose2d current_pose = initial_pose;
    double current_cost = compute_se2_huber_cost(
        correspondences,
        active_indices,
        current_pose,
        0.0,
        tentative_track_weight,
        noise_model,
        pitch_cfg,
        solver_cfg
    );
    double damping = solver_cfg.lm_initial_damping;

    for (uint32_t iter = 0; iter < solver_cfg.max_iterations; ++iter) {
        const Se2NormalEquations normal = accumulate_se2_normal_equations(
            correspondences,
            active_indices,
            current_pose,
            0.0,
            true,
            tentative_track_weight,
            noise_model,
            pitch_cfg,
            solver_cfg
        );

        Eigen::Matrix3d damped_h = normal.hessian;
        for (int32_t k = 0; k < 3; ++k) {
            damped_h(k, k) += damping * std::max(1.0, normal.hessian(k, k));
        }

        const Eigen::FullPivLU<Eigen::Matrix3d> lu(damped_h);
        if (!lu.isInvertible()) {
            break;
        }

        const Eigen::Vector3d step = lu.solve(-normal.gradient);
        if (!step.allFinite() || step.norm() < solver_cfg.convergence_step_tol) {
            break;
        }

        const geometry::Pose2d candidate_pose = current_pose.plus(step);
        const double candidate_cost = compute_se2_huber_cost(
            correspondences,
            active_indices,
            candidate_pose,
            0.0,
            tentative_track_weight,
            noise_model,
            pitch_cfg,
            solver_cfg
        );
        if (candidate_cost < current_cost) {
            current_pose = candidate_pose;
            current_cost = candidate_cost;
            damping = std::max(
                solver_cfg.lm_min_damping,
                damping * solver_cfg.lm_damping_decrease_factor
            );
        } else {
            damping = std::min(
                solver_cfg.lm_max_damping,
                damping * solver_cfg.lm_damping_increase_factor
            );
        }
    }

    // Apply the final pitch-decoupled longitudinal displacement at the refined yaw angle,
    // followed by a brief pitch-compensated Gauss-Newton polish so (dx, dy, dyaw) remain jointly stationary.
    double final_pitch_beta = 0.0;
    if (utils::siValue(pitch_cfg.pitch_coupling_sigma) > 0.0 &&
        active_indices.size() >= pitch_cfg.pitch_decoupling_min_correspondences) {
        const PitchDecoupledLongitudinal pitch_lon = solve_pitch_decoupled_longitudinal(
            correspondences,
            active_indices,
            utils::siValue(current_pose.yaw),
            tentative_track_weight,
            noise_model,
            pitch_cfg
        );
        final_pitch_beta = pitch_lon.pitch_beta_per_m;

        const double dx_lm = utils::siValue(current_pose.x());
        const double dy_lm = utils::siValue(current_pose.y());
        const double yaw_rad = utils::siValue(current_pose.yaw);
        const double dy_corrected =
            dy_lm + 0.5 * (pitch_lon.delta_x_m - dx_lm) * yaw_rad;
        current_pose.translation = utils::pos2d(pitch_lon.delta_x_m, dy_corrected);

        const double pitch_cost = compute_se2_huber_cost(
            correspondences,
            active_indices,
            current_pose,
            final_pitch_beta,
            tentative_track_weight,
            noise_model,
            pitch_cfg,
            solver_cfg
        );
        Se2NormalEquations polish_normal = accumulate_se2_normal_equations(
            correspondences,
            active_indices,
            current_pose,
            final_pitch_beta,
            true,
            tentative_track_weight,
            noise_model,
            pitch_cfg,
            solver_cfg
        );
        // Anchor dx to the pitch-decoupled estimate while allowing dy and dyaw to adjust consistently.
        polish_normal.hessian(0, 0) += pitch_cfg.pitch_polish_dx_anchor_info;
        const Eigen::FullPivLU<Eigen::Matrix3d> lu(polish_normal.hessian);
        if (lu.isInvertible()) {
            const Eigen::Vector3d step = lu.solve(-polish_normal.gradient);
            if (step.allFinite()) {
                const geometry::Pose2d polished = current_pose.plus(step);
                const double polished_cost = compute_se2_huber_cost(
                    correspondences,
                    active_indices,
                    polished,
                    final_pitch_beta,
                    tentative_track_weight,
                    noise_model,
                    pitch_cfg,
                    solver_cfg
                );
                if (polished_cost < pitch_cost) {
                    current_pose = polished;
                    // Refresh beta_theta only when polish adjusted yaw noticeably.
                    if (std::abs(utils::siValue(current_pose.yaw) - yaw_rad) > 1.0e-9) {
                        final_pitch_beta = solve_pitch_decoupled_longitudinal(
                            correspondences,
                            active_indices,
                            utils::siValue(current_pose.yaw),
                            tentative_track_weight,
                            noise_model,
                            pitch_cfg
                        ).pitch_beta_per_m;
                    }
                }
            }
        }
    }

    return RefinedSe2Estimate{
        .pose = current_pose,
        .pitch_beta_per_m = final_pitch_beta
    };
}

} // namespace odometry

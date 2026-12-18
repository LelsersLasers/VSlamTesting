#include "odometry/se2_registration.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>

namespace odometry {

namespace {

// Computes shared calibration/chassis covariance floor so $N$ correlated measurements in the same frame
// do not artificially shrink pose uncertainty to zero as $1/N$.
[[nodiscard]] geometry::LocalPoseCovariance3d compute_shared_calibration_covariance(
    const geometry::Pose2d& relative_pose,
    const ObservabilityGateConfig& obs_cfg
) noexcept {
    const Eigen::Vector2d disp_m = utils::siValue(relative_pose.translation);
    const double step_norm_m = disp_m.norm();
    const double trans_floor_m = utils::siValue(obs_cfg.shared_trans_floor_sigma);
    const double yaw_floor_rad = utils::siValue(obs_cfg.shared_yaw_floor_sigma);

    const double sigma_x = std::hypot(
        trans_floor_m,
        obs_cfg.shared_trans_fraction_sigma * std::abs(disp_m.x())
    );
    const double sigma_y = std::hypot(
        trans_floor_m,
        obs_cfg.shared_trans_fraction_sigma *
            std::max(obs_cfg.shared_lateral_step_fraction * step_norm_m, std::abs(disp_m.y()))
    );
    const double sigma_psi = std::hypot(
        yaw_floor_rad,
        obs_cfg.shared_trans_fraction_sigma * std::abs(utils::siValue(relative_pose.yaw))
    );

    Eigen::Matrix3d shared_cov = Eigen::Matrix3d::Zero();
    shared_cov(0, 0) = sigma_x * sigma_x;
    shared_cov(1, 1) = sigma_y * sigma_y;
    shared_cov(2, 2) = sigma_psi * sigma_psi;
    return geometry::LocalPoseCovariance3d{shared_cov};
}

// Evaluates geometric conditioning, Schur-marginalized pitch uncertainty, SPD covariance inversion,
// and physical motion plausibility for a refined registration solution.
void evaluate_registration_observability(
    const Se2NormalEquations& post_fit,
    size_t final_inlier_count,
    const geometry::Pose2d& refined_pose,
    utils::Duration dt,
    const RegistrationConfig& config,
    RegistrationResult& result
) noexcept {
    const Eigen::Matrix3d& cone_info_matrix = post_fit.hessian;

    if (result.spatial_spread < config.observability.min_spatial_spread) {
        result.status = RegistrationStatus::DegenerateGeometry;
        return;
    }
    if (cone_info_matrix(0, 0) <= 1.0e-6 ||
        cone_info_matrix(1, 1) <= 1.0e-6 ||
        cone_info_matrix(2, 2) <= 1.0e-6) {
        result.status = RegistrationStatus::DegenerateGeometry;
        return;
    }

    const NonHolonomicConstraintEval nh =
        evaluate_nonholonomic_constraint(refined_pose, config.solver);
    Eigen::Matrix3d marginalized_cone_info = cone_info_matrix;
    const bool has_pitch_depth_span =
        (post_fit.max_depth_m - post_fit.min_depth_m) >=
        utils::siValue(config.pitch.min_pitch_decoupling_depth_span);
    if (utils::siValue(config.pitch.pitch_coupling_sigma) > 0.0 &&
        final_inlier_count >= config.pitch.pitch_decoupling_min_correspondences &&
        has_pitch_depth_span) {
        const double sigma_beta = utils::siValue(config.pitch.pitch_coupling_sigma);
        const double prior_beta_info = 1.0 / (sigma_beta * sigma_beta);
        const double total_beta_info = prior_beta_info + post_fit.pitch_self_info;
        if (total_beta_info > 1.0e-12) {
            marginalized_cone_info -=
                (post_fit.pose_pitch_cross_info * post_fit.pose_pitch_cross_info.transpose()) /
                total_beta_info;
        }
    }
    const Eigen::Matrix3d full_info_matrix =
        marginalized_cone_info + nh.information_inv_m2 * (nh.jacobian * nh.jacobian.transpose());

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
        return;
    }

    const Eigen::Vector3d evals = eig_solver.eigenvalues();
    if (evals(0) <= 1.0e-6) {
        result.status = RegistrationStatus::DegenerateGeometry;
        return;
    }
    result.condition_number = evals(2) / evals(0);
    if (result.condition_number > config.observability.max_condition_number) {
        result.status = RegistrationStatus::DegenerateGeometry;
        return;
    }

    // Invert full constrained SPD information matrix and add shared calibration covariance floor.
    const Eigen::Matrix3d sym_full_info =
        0.5 * (full_info_matrix + full_info_matrix.transpose());
    const Eigen::LDLT<Eigen::Matrix3d> info_ldlt(sym_full_info);
    if (info_ldlt.info() != Eigen::Success ||
        !info_ldlt.isPositive() ||
        (info_ldlt.vectorD().array() <= 1.0e-9).any()) {
        result.status = RegistrationStatus::DegenerateGeometry;
        return;
    }
    const Eigen::Matrix3d inv_info = info_ldlt.solve(Eigen::Matrix3d::Identity());
    if (!inv_info.allFinite()) {
        result.status = RegistrationStatus::DegenerateGeometry;
        return;
    }
    result.covariance =
        geometry::LocalPoseCovariance3d{0.5 * (inv_info + inv_info.transpose())} +
        compute_shared_calibration_covariance(refined_pose, config.observability);

    // Check physical plausibility of translation speed and yaw rate over clamped dt.
    const double dt_s = std::max(1.0e-3, utils::siValue(dt));
    const utils::Duration safe_dt = utils::duration(dt_s);
    const utils::Speed step_speed = utils::norm(refined_pose.translation) / safe_dt;
    const utils::AngularSpeed step_yaw_rate =
        utils::angle(std::abs(utils::siValue(refined_pose.yaw))) / safe_dt;
    if (step_speed > config.observability.max_plausible_speed ||
        step_yaw_rate > config.observability.max_plausible_yaw_rate) {
        result.status = RegistrationStatus::UnrealisticMotion;
        return;
    }

    // Classify as Success vs. WeakGeometry (e.g. minimal 2-cone update or elevated condition number).
    const bool is_weak =
        (final_inlier_count < config.consensus.min_well_constrained_inliers) ||
        (result.condition_number > config.observability.weak_condition_number);
    result.status = is_weak
        ? RegistrationStatus::WeakGeometry
        : RegistrationStatus::Success;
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
    return extract_correspondences(tracks, config.filter, config.noise_model);
}

std::optional<geometry::Pose2d> solve_nonholonomic_se2(
    const std::vector<ConeCorrespondence>& correspondences,
    const std::vector<size_t>& subset_indices,
    const RegistrationConfig& config
) {
    return solve_nonholonomic_se2(
        correspondences,
        subset_indices,
        config.filter.tentative_track_weight,
        config.noise_model
    );
}

Se2ResidualEvaluation evaluate_se2_residual_and_jacobian(
    const ConeCorrespondence& corr,
    const geometry::Pose2d& relative_pose,
    const RegistrationConfig& config
) noexcept {
    return evaluate_se2_residual_and_jacobian(corr, relative_pose, config.noise_model);
}

geometry::Pose2d refine_weighted_se2(
    const std::vector<ConeCorrespondence>& correspondences,
    const std::vector<size_t>& initial_inliers,
    const geometry::Pose2d& initial_pose,
    const RegistrationConfig& config
) {
    return refine_weighted_se2_with_pitch(
        correspondences,
        initial_inliers,
        initial_pose,
        config.filter.tentative_track_weight,
        config.noise_model,
        config.pitch,
        config.solver
    ).pose;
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

    if (correspondences.size() < config.consensus.min_inliers) {
        result.status = RegistrationStatus::InsufficientCorrespondences;
        result.outlier_count = correspondences.size();
        return result;
    }

    // 1. Run 2-point minimal subset consensus to reject outlier correspondences.
    const ConsensusHypothesis consensus = find_consensus_inliers(
        correspondences,
        config.filter.tentative_track_weight,
        config.noise_model,
        config.pitch,
        config.consensus
    );
    if (consensus.inliers.size() < config.consensus.min_inliers) {
        result.status = RegistrationStatus::OutlierDominated;
        result.outlier_count = correspondences.size();
        return result;
    }

    // 2. Fit closed-form decoupled non-holonomic SE(2) initial estimate on the consensus inlier set.
    const std::optional<geometry::Pose2d> initial_pose = solve_nonholonomic_se2(
        correspondences,
        consensus.inliers,
        config.filter.tentative_track_weight,
        config.noise_model
    );
    if (!initial_pose.has_value()) {
        result.status = RegistrationStatus::DegenerateGeometry;
        result.outlier_count = correspondences.size();
        return result;
    }

    // 3. Refine using decoupled anisotropic observation covariances, Huber loss, and pitch decoupling.
    const RefinedSe2Estimate refined = refine_weighted_se2_with_pitch(
        correspondences,
        consensus.inliers,
        *initial_pose,
        config.filter.tentative_track_weight,
        config.noise_model,
        config.pitch,
        config.solver
    );

    // 4. Classify final inliers vs. outliers and assemble the post-fit Fisher information matrix.
    std::vector<size_t> final_inliers;
    final_inliers.reserve(correspondences.size());
    result.inlier_track_ids.reserve(correspondences.size());

    for (size_t i = 0; i < correspondences.size(); ++i) {
        const Se2ResidualEvaluation eval = evaluate_pitch_compensated_residual(
            correspondences[i],
            refined.pose,
            refined.pitch_beta_per_m,
            config.noise_model,
            config.pitch
        );
        if (eval.mahalanobis_distance <= config.consensus.inlier_mahalanobis_gate) {
            final_inliers.push_back(i);
            result.inlier_track_ids.push_back(correspondences[i].track_id);
        }
    }

    result.inlier_count = final_inliers.size();
    result.outlier_count = correspondences.size() - final_inliers.size();
    result.relative_pose = refined.pose;

    if (final_inliers.size() < config.consensus.min_inliers) {
        result.status = RegistrationStatus::InsufficientCorrespondences;
        return result;
    }

    // 5. Reject outlier-dominated frames when candidate count meets threshold.
    const double inlier_ratio =
        static_cast<double>(final_inliers.size()) /
        static_cast<double>(correspondences.size());
    if (correspondences.size() >= config.consensus.min_candidates_for_inlier_ratio_check &&
        inlier_ratio < config.consensus.min_inlier_ratio) {
        result.status = RegistrationStatus::OutlierDominated;
        return result;
    }

    const Se2NormalEquations post_fit = accumulate_se2_normal_equations(
        correspondences,
        final_inliers,
        refined.pose,
        refined.pitch_beta_per_m,
        false,
        config.filter.tentative_track_weight,
        config.noise_model,
        config.pitch,
        config.solver
    );

    result.rms_residual = utils::length(
        std::sqrt(post_fit.sum_sq_residual_m2 / static_cast<double>(final_inliers.size()))
    );
    result.spatial_spread =
        compute_inlier_spatial_spread(correspondences, final_inliers);

    // 6. Check spatial spread, Schur-marginalized covariance, conditioning, and motion plausibility.
    evaluate_registration_observability(
        post_fit,
        final_inliers.size(),
        refined.pose,
        dt,
        config,
        result
    );

    return result;
}

} // namespace odometry

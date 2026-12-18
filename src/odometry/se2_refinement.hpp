#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include <Eigen/Core>

#include "camera/camera_calibration.hpp"
#include "geometry/se2.hpp"
#include "odometry/se2_correspondence.hpp"
#include "utils/quantities.hpp"

namespace odometry {

// Pitch-decoupled longitudinal registration parameters:
// Models apparent longitudinal ground-plane shift under dynamic chassis pitch $\Delta\theta$ as
// $\Delta X_i = \Delta x + \beta_\theta \bar{x}_i^2$ ($\beta_\theta = -\Delta\theta / Z_{\text{cam}}$)
// with Gaussian prior $\beta_\theta \sim \mathcal{N}(0, \sigma_\beta^2)$.
struct PitchDecouplingConfig {
    utils::Length longitudinal_depth_scale{utils::length(5.0)};
    utils::Curvature pitch_coupling_sigma{utils::curvature(0.0012)};
    utils::Length min_pitch_decoupling_depth_span{utils::length(2.0)};
    utils::Length pitch_decoupling_huber_threshold{utils::length(0.08)};
    utils::Length pitch_decoupling_min_depth{utils::length(1.5)};
    double pitch_decoupling_depth_noise_scale{0.60};
    size_t pitch_decoupling_min_correspondences{3};
    uint32_t pitch_decoupling_irls_iterations{4};
    double pitch_polish_dx_anchor_info{1.0e6};
};

// Levenberg-Marquardt iterative solver and non-holonomic circular-arc constraint parameters.
struct LmSolverConfig {
    utils::Length nonholonomic_lateral_sigma{utils::length(0.003)};
    double huber_threshold{1.8};
    uint32_t max_iterations{12};
    double convergence_step_tol{1.0e-6};
    double lm_initial_damping{1.0e-3};
    double lm_min_damping{1.0e-7};
    double lm_max_damping{1.0e4};
    double lm_damping_decrease_factor{0.5};
    double lm_damping_increase_factor{4.0};
};

// Analytical residual, combined observation covariance, and Jacobian for one correspondence.
struct Se2ResidualEvaluation {
    Eigen::Vector2d residual_m{Eigen::Vector2d::Zero()};
    Eigen::Matrix2d combined_covariance_m2{Eigen::Matrix2d::Identity()};
    Eigen::Matrix2d information_inv_m2{Eigen::Matrix2d::Identity()};
    Eigen::Matrix<double, 2, 3> jacobian{Eigen::Matrix<double, 2, 3>::Zero()};
    double mahalanobis_distance{0.0};
};

// Non-holonomic circular-arc kinematic residual and Jacobian:
// $$ r_{\text{nh}}(\Delta x, \Delta y, \Delta\psi) = \Delta y - \frac{1}{2}\,\Delta x\,\Delta\psi, \quad J_{\text{nh}} = \begin{bmatrix} -\frac{1}{2}\Delta\psi & 1 & -\frac{1}{2}\Delta x \end{bmatrix} $$
struct NonHolonomicConstraintEval {
    double residual_m{0.0};
    Eigen::Vector3d jacobian{Eigen::Vector3d::Zero()};
    double information_inv_m2{1.0};
};

// Jointly estimated forward displacement $\Delta x$ and pitch coupling $\beta_\theta = -\Delta\theta / Z_{\text{cam}}$.
struct PitchDecoupledLongitudinal {
    double delta_x_m{0.0};
    double pitch_beta_per_m{0.0};
};

// Accumulated Huber-weighted normal equations for SE(2) refinement and post-fit Fisher information.
struct Se2NormalEquations {
    Eigen::Matrix3d hessian{Eigen::Matrix3d::Zero()};
    Eigen::Vector3d gradient{Eigen::Vector3d::Zero()};
    Eigen::Vector3d pose_pitch_cross_info{Eigen::Vector3d::Zero()};
    double pitch_self_info{0.0};
    double sum_sq_residual_m2{0.0};
    double min_depth_m{0.0};
    double max_depth_m{0.0};
};

// Joint output of LM refinement and final pitch-decoupled longitudinal polish.
struct RefinedSe2Estimate {
    geometry::Pose2d pose{geometry::Pose2d::identity()};
    double pitch_beta_per_m{0.0};
};

// Evaluates the 2D residual $\mathbf{r}_i(\Delta T) = R(\Delta\psi)\,\mathbf{p}_i + \Delta\mathbf{t} - \mathbf{q}_i$,
// decoupled vehicle-frame covariance $S_i = \text{diag}(\sigma_{x,i}^2, \sigma_{y,i}^2)$,
// and $2 \times 3$ analytical Jacobian $J_i = \frac{\partial \mathbf{r}_i}{\partial (\Delta x, \Delta y, \Delta\psi)}$.
[[nodiscard]] Se2ResidualEvaluation evaluate_se2_residual_and_jacobian(
    const ConeCorrespondence& corr,
    const geometry::Pose2d& relative_pose,
    const camera::ConeNoiseModelConfig& noise_model
) noexcept;

// Evaluates SE(2) residual and Jacobian with longitudinal pitch-coupling compensation $\beta_\theta \bar{x}_i^2$.
[[nodiscard]] Se2ResidualEvaluation evaluate_pitch_compensated_residual(
    const ConeCorrespondence& corr,
    const geometry::Pose2d& relative_pose,
    double pitch_beta_per_m,
    const camera::ConeNoiseModelConfig& noise_model,
    const PitchDecouplingConfig& pitch_cfg
) noexcept;

// Evaluates the circular-arc non-holonomic kinematic constraint at relative_pose.
[[nodiscard]] NonHolonomicConstraintEval evaluate_nonholonomic_constraint(
    const geometry::Pose2d& relative_pose,
    const LmSolverConfig& solver_cfg
) noexcept;

// Jointly estimates forward displacement $\Delta x$ and dynamic pitch coupling $\beta_\theta$
// using Huber-weighted ridge regression with Gaussian prior $\beta_\theta \sim \mathcal{N}(0, \sigma_\beta^2)$.
[[nodiscard]] PitchDecoupledLongitudinal solve_pitch_decoupled_longitudinal(
    std::span<const ConeCorrespondence> correspondences,
    std::span<const size_t> active_indices,
    double delta_yaw_rad,
    double tentative_track_weight,
    const camera::ConeNoiseModelConfig& noise_model,
    const PitchDecouplingConfig& pitch_cfg
) noexcept;

// Evaluates total Huber loss over active_indices plus the non-holonomic circular-arc constraint.
[[nodiscard]] double compute_se2_huber_cost(
    std::span<const ConeCorrespondence> correspondences,
    std::span<const size_t> active_indices,
    const geometry::Pose2d& pose,
    double pitch_beta_per_m,
    double tentative_track_weight,
    const camera::ConeNoiseModelConfig& noise_model,
    const PitchDecouplingConfig& pitch_cfg,
    const LmSolverConfig& solver_cfg
) noexcept;

// Unified Huber-weighted normal-equation accumulator for cone correspondences (and optional non-holonomic constraint).
[[nodiscard]] Se2NormalEquations accumulate_se2_normal_equations(
    std::span<const ConeCorrespondence> correspondences,
    std::span<const size_t> active_indices,
    const geometry::Pose2d& pose,
    double pitch_beta_per_m,
    bool include_nonholonomic_constraint,
    double tentative_track_weight,
    const camera::ConeNoiseModelConfig& noise_model,
    const PitchDecouplingConfig& pitch_cfg,
    const LmSolverConfig& solver_cfg
) noexcept;

// Refines an initial SE(2) relative pose using anisotropic observation covariances, Huber loss,
// non-holonomic arc constraint, and a final pitch-decoupled longitudinal polish.
[[nodiscard]] RefinedSe2Estimate refine_weighted_se2_with_pitch(
    std::span<const ConeCorrespondence> correspondences,
    std::span<const size_t> initial_inliers,
    const geometry::Pose2d& initial_pose,
    double tentative_track_weight,
    const camera::ConeNoiseModelConfig& noise_model,
    const PitchDecouplingConfig& pitch_cfg,
    const LmSolverConfig& solver_cfg
);

} // namespace odometry

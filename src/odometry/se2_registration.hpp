#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <Eigen/Core>

#include "geometry/frames.hpp"
#include "mapping/local_cone_mapper.hpp"
#include "tracking/cone_tracker.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace odometry {

// Matched local cone observation pair across consecutive frames $k-1$ and $k$.
struct ConeCorrespondence {
    utils::TrackId track_id{};
    tracking::TrackState track_state{tracking::TrackState::Tentative};
    mapping::LocalConeObservation prev_observation{};
    mapping::LocalConeObservation curr_observation{};
    double weight{1.0};
};

// Result of extracting and pre-filtering consecutive-frame correspondences from active tracks.
struct ExtractedCorrespondences {
    std::vector<ConeCorrespondence> correspondences{};
    size_t near_horizon_rejected_count{0};
};

// Outcome classification for a single frame-to-frame SE(2) registration attempt.
enum class RegistrationStatus : uint8_t {
    Success = 0,
    WeakGeometry = 1,
    InsufficientCorrespondences = 2,
    DegenerateGeometry = 3,
    OutlierDominated = 4,
    UnrealisticMotion = 5
};

// Tunable parameters for 2D rigid registration, anisotropic refinement, and degeneracy rejection.
struct RegistrationConfig {
    size_t min_inliers{2};
    size_t min_well_constrained_inliers{3};
    size_t max_consensus_candidates{14};

    utils::Length max_registration_range{utils::length(28.0)};
    utils::Area max_observation_variance{utils::area(6.25)};

    utils::Length min_pair_baseline{utils::length(0.50)};
    utils::Length max_pair_distance_mismatch{utils::length(1.20)};
    utils::Length min_spatial_spread{utils::length(0.40)};

    // Decoupled vehicle-frame measurement noise model parameters:
    // - longitudinal_sigma_floor: physical cone base depth floor added in quadrature to $\Sigma_{xx}$
    // - lateral_sigma_floor: physical cone base centroid lateral floor added in quadrature to Schur-complement lateral variance $\Sigma_{yy} - \Sigma_{xy}^2 / \Sigma_{xx}$
    // - uncorrelated_radial_lateral_weight: fraction of radial-to-lateral variance $\Sigma_{xy}^2 / \Sigma_{xx}$ retained for independent per-cone depth jitter on off-axis bearings
    // - nonholonomic_lateral_sigma: circular-arc kinematic constraint tightness on $r_{\text{nh}} = \Delta y - \frac{1}{2}\Delta x\Delta\psi$
    utils::Length longitudinal_sigma_floor{utils::length(0.05)};
    utils::Length lateral_sigma_floor{utils::length(0.035)};
    double uncorrelated_radial_lateral_weight{0.0035};
    utils::Length nonholonomic_lateral_sigma{utils::length(0.003)};

    // Pitch-decoupled longitudinal registration parameters:
    // Models apparent longitudinal ground-plane shift under dynamic chassis pitch $\Delta\theta$ as
    // $\Delta X_i = \Delta x + \beta_\theta \bar{x}_i^2$ ($\beta_\theta = -\Delta\theta / Z_{\text{cam}}$) with Gaussian prior $\sigma_\beta$.
    utils::Length longitudinal_depth_scale{utils::length(5.0)};
    utils::Curvature pitch_coupling_sigma{utils::curvature(0.0012)};
    utils::Length min_pitch_decoupling_depth_span{utils::length(2.0)};
    utils::Length pitch_decoupling_huber_threshold{utils::length(0.08)};
    utils::Length pitch_decoupling_min_depth{utils::length(1.5)};
    double pitch_decoupling_depth_noise_scale{0.60};
    size_t pitch_decoupling_min_correspondences{3};
    uint32_t pitch_decoupling_irls_iterations{4};
    double pitch_polish_dx_anchor_info{1.0e6};

    double consensus_mahalanobis_gate{3.2};
    double inlier_mahalanobis_gate{3.0};
    double huber_threshold{1.8};
    double min_inlier_ratio{0.35};
    size_t min_candidates_for_inlier_ratio_check{4};

    uint32_t max_iterations{12};
    double convergence_step_tol{1.0e-6};
    double lm_initial_damping{1.0e-3};
    double lm_min_damping{1.0e-7};
    double lm_max_damping{1.0e4};
    double lm_damping_decrease_factor{0.5};
    double lm_damping_increase_factor{4.0};

    double max_condition_number{1.0e5};
    double weak_condition_number{2.5e3};

    utils::Speed max_plausible_speed{utils::speed(35.0)};
    utils::AngularSpeed max_plausible_yaw_rate{utils::angularSpeed(4.5)};

    double shared_trans_fraction_sigma{0.035};
    double shared_lateral_step_fraction{0.25};
    utils::Length shared_trans_floor_sigma{utils::length(0.012)};
    utils::Angle shared_yaw_floor_sigma{utils::degAngle(0.18)};
    double tentative_track_weight{0.65};
    uint32_t min_track_consecutive_hits{2};
};

// Analytical residual, combined observation covariance, and Jacobian for one correspondence.
struct Se2ResidualEvaluation {
    Eigen::Vector2d residual_m{Eigen::Vector2d::Zero()};
    Eigen::Matrix2d combined_covariance_m2{Eigen::Matrix2d::Identity()};
    Eigen::Matrix2d information_inv_m2{Eigen::Matrix2d::Identity()};
    Eigen::Matrix<double, 2, 3> jacobian{Eigen::Matrix<double, 2, 3>::Zero()};
    double mahalanobis_distance{0.0};
};

// Full output of a relative SE(2) pose estimation step between consecutive frames.
struct RegistrationResult {
    RegistrationStatus status{RegistrationStatus::InsufficientCorrespondences};
    geometry::Pose2d relative_pose{geometry::Pose2d::identity()};
    Eigen::Matrix3d covariance{Eigen::Matrix3d::Identity()};

    size_t candidate_count{0};
    size_t inlier_count{0};
    size_t outlier_count{0};
    size_t near_horizon_rejected_count{0};

    utils::Length rms_residual{utils::length(0.0)};
    utils::Length spatial_spread{utils::length(0.0)};
    double condition_number{0.0};
    std::vector<utils::TrackId> inlier_track_ids{};

    // Returns true when the registration produced a usable pose update (Success or WeakGeometry).
    [[nodiscard]] bool is_accepted() const noexcept {
        return this->status == RegistrationStatus::Success ||
               this->status == RegistrationStatus::WeakGeometry;
    }
};

// Maps a RegistrationStatus enum value to a short human-readable diagnostic label.
[[nodiscard]] const char* registration_status_to_label(
    RegistrationStatus status
) noexcept;

// Extracts consecutive-frame matched cone correspondences from active tracks and rejects near-horizon outliers.
[[nodiscard]] ExtractedCorrespondences extract_correspondences(
    const std::vector<tracking::ConeTrack>& tracks,
    const RegistrationConfig& config = {}
);

// Baseline weighted 2D rigid Kabsch/SVD solver finding $\Delta T_{v_{k-1} \leftarrow v_k} \in \text{SE}(2)$ that minimizes:
// $$ \sum_{i} w_i \left\| R(\Delta\psi)\,\mathbf{p}_i + \Delta\mathbf{t} - \mathbf{q}_i \right\|_2^2 $$
[[nodiscard]] std::optional<geometry::Pose2d> solve_kabsch_se2(
    const std::vector<ConeCorrespondence>& correspondences,
    const std::vector<size_t>& subset_indices = {}
);

// Closed-form decoupled non-holonomic SE(2) solver for forward-looking vehicle cone correspondences:
// $$ \Delta\psi = \frac{\sum w_{y,i}\,\bar{x}_i\,(q_{i,y} - p_{i,y})}{\sum w_{y,i}\,\bar{x}_i^2}, \quad \Delta x = \frac{\sum w_{x,i}\,\bigl(q_{i,x} - (p_{i,x}\cos\Delta\psi - p_{i,y}\sin\Delta\psi)\bigr)}{\sum w_{x,i}}, \quad \Delta y = \frac{1}{2}\,\Delta x\,\Delta\psi $$
[[nodiscard]] std::optional<geometry::Pose2d> solve_nonholonomic_se2(
    const std::vector<ConeCorrespondence>& correspondences,
    const std::vector<size_t>& subset_indices = {},
    const RegistrationConfig& config = {}
);

// Evaluates the 2D residual $\mathbf{r}_i(\Delta T) = R(\Delta\psi)\,\mathbf{p}_i + \Delta\mathbf{t} - \mathbf{q}_i$,
// decoupled vehicle-frame covariance $S_i = \text{diag}(\sigma_{x,i}^2, \sigma_{y,i}^2)$,
// and $2 \times 3$ analytical Jacobian $J_i = \frac{\partial \mathbf{r}_i}{\partial (\Delta x, \Delta y, \Delta\psi)}$.
[[nodiscard]] Se2ResidualEvaluation evaluate_se2_residual_and_jacobian(
    const ConeCorrespondence& corr,
    const geometry::Pose2d& relative_pose,
    const RegistrationConfig& config = {}
) noexcept;

// Refines an initial SE(2) relative pose using anisotropic observation covariances and Huber robust loss.
[[nodiscard]] geometry::Pose2d refine_weighted_se2(
    const std::vector<ConeCorrespondence>& correspondences,
    const std::vector<size_t>& initial_inliers,
    const geometry::Pose2d& initial_pose,
    const RegistrationConfig& config = {}
);

// Runs the complete relative SE(2) registration pipeline: 2-point minimal subset consensus,
// closed-form non-holonomic SE(2) initialization, Huber-weighted anisotropic refinement, and degeneracy/observability gating.
[[nodiscard]] RegistrationResult estimate_relative_pose(
    const std::vector<ConeCorrespondence>& correspondences,
    utils::Duration dt,
    const RegistrationConfig& config = {},
    size_t near_horizon_rejected_count = 0
);

} // namespace odometry

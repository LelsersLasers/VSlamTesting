#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "camera/camera_calibration.hpp"
#include "geometry/se2.hpp"
#include "odometry/se2_correspondence.hpp"
#include "odometry/se2_refinement.hpp"
#include "odometry/se2_solvers.hpp"
#include "tracking/cone_tracker.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace odometry {

// Outcome classification for a single frame-to-frame SE(2) registration attempt.
enum class RegistrationStatus : uint8_t {
    Success = 0,
    WeakGeometry = 1,
    InsufficientCorrespondences = 2,
    DegenerateGeometry = 3,
    OutlierDominated = 4,
    UnrealisticMotion = 5
};

// Geometric conditioning, physical motion plausibility, and shared calibration floor parameters.
struct ObservabilityGateConfig {
    utils::Length min_spatial_spread{utils::length(0.40)};
    double max_condition_number{1.0e5};
    double weak_condition_number{2.5e3};
    utils::Speed max_plausible_speed{utils::speed(35.0)};
    utils::AngularSpeed max_plausible_yaw_rate{utils::angularSpeed(4.5)};
    double shared_trans_fraction_sigma{0.035};
    double shared_lateral_step_fraction{0.25};
    utils::Length shared_trans_floor_sigma{utils::length(0.012)};
    utils::Angle shared_yaw_floor_sigma{utils::degAngle(0.18)};
};

// Tunable parameters for 2D rigid registration, anisotropic refinement, and degeneracy rejection.
struct RegistrationConfig {
    CorrespondenceFilterConfig filter{};
    camera::ConeNoiseModelConfig noise_model{};
    PitchDecouplingConfig pitch{};
    ConsensusConfig consensus{};
    LmSolverConfig solver{};
    ObservabilityGateConfig observability{};
};

// Full output of a relative SE(2) pose estimation step between consecutive frames.
struct RegistrationResult {
    RegistrationStatus status{RegistrationStatus::InsufficientCorrespondences};
    geometry::Pose2d relative_pose{geometry::Pose2d::identity()};
    geometry::LocalPoseCovariance3d covariance{geometry::LocalPoseCovariance3d::identity()};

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

// Convenience overload delegating to extract_correspondences(tracks, config.filter, config.noise_model).
[[nodiscard]] ExtractedCorrespondences extract_correspondences(
    const std::vector<tracking::ConeTrack>& tracks,
    const RegistrationConfig& config = {}
);

// Convenience overload delegating to solve_nonholonomic_se2(..., config.filter.tentative_track_weight, config.noise_model).
[[nodiscard]] std::optional<geometry::Pose2d> solve_nonholonomic_se2(
    const std::vector<ConeCorrespondence>& correspondences,
    const std::vector<size_t>& subset_indices = {},
    const RegistrationConfig& config = {}
);

// Convenience overload delegating to evaluate_se2_residual_and_jacobian(..., config.noise_model).
[[nodiscard]] Se2ResidualEvaluation evaluate_se2_residual_and_jacobian(
    const ConeCorrespondence& corr,
    const geometry::Pose2d& relative_pose,
    const RegistrationConfig& config = {}
) noexcept;

// Convenience overload refiner returning only the refined SE(2) pose.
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

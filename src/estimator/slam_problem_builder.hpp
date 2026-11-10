#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "mapping/global_cone_map.hpp"
#include "odometry/monocular_odometry.hpp"
#include "slam/factor_graph.hpp"
#include "slam/optimizer.hpp"
#include "slam/state.hpp"
#include "utils/quantities.hpp"

namespace estimator {

// Policy controlling when consecutive-frame RelativePoseFactors are inserted into the SLAM graph.
enum class RelativePoseFactorPolicy : uint8_t {
    Never = 0,
    UnconstrainedPosesOnly = 1,
    Always = 2
};

// Configuration for factor-graph construction, measurement conditioning, and online optimization.
struct SlamBackendConfig {
    slam::OptimizerConfig optimizer{
        .max_iterations = 8,
        .step_norm_tol = 1.0e-4,
        .relative_cost_tol = 1.0e-4
    };
    RelativePoseFactorPolicy relative_pose_policy{
        RelativePoseFactorPolicy::UnconstrainedPosesOnly
    };
    uint64_t optimize_every_n_frames{3};
    uint64_t reobservation_min_frame_gap{90};

    size_t min_shared_multiview_landmarks{2};
    utils::Length min_multiview_spatial_spread{utils::length(0.60)};

    double huber_cone_threshold{2.2};
    double huber_relative_pose_threshold{3.0};

    utils::Length anchor_prior_trans_sigma{utils::length(1.0e-4)};
    utils::Angle anchor_prior_yaw_sigma{utils::angle(1.0e-4)};

    // Planar circular-arc tangent tightness ($\sigma_{\text{arc}} \le 0$ disables PlanarArcMotionFactors).
    utils::Length planar_arc_lateral_sigma{utils::length(0.005)};

    // Constant-velocity second-difference smoothness sigmas ($\sigma_{\Delta v_x} \le 0$ disables ConstantVelocityMotionFactors).
    utils::Length constant_velocity_lon_sigma{utils::length(0.03)};
    utils::Angle constant_velocity_yaw_sigma{utils::degAngle(1.2)};

    // Vehicle-frame decoupled measurement noise model matching monocular camera bearing vs depth physics:
    // longitudinal depth variance is inflated by equicorrelation factor $1 + \rho_x (\min(N, N_{\max}) - 1)$
    // so shared chassis-pitch bias across consecutive frames cannot overpower camera bearing in corners.
    utils::Length cone_longitudinal_sigma_floor{utils::length(0.05)};
    utils::Length cone_lateral_sigma_floor{utils::length(0.035)};
    double uncorrelated_radial_lateral_weight{0.0035};
    double depth_correlation_rho{1.0};
    size_t max_correlated_depth_frames{12};
    double max_cone_factor_variance_m2{6.25};

    utils::Length min_landmark_positional_sigma{utils::length(0.04)};
    double repeated_observation_information_gain{0.65};

    utils::Length fallback_rel_trans_sigma{utils::length(0.25)};
    utils::Angle fallback_rel_yaw_sigma{utils::degAngle(3.5)};
    double marginal_diagonal_reg{1.0e-9};
};

// Standalone factor-graph problem constructed from an existing trajectory and persistent cone map.
struct BuiltSlamProblem {
    slam::State initial_state{};
    slam::FactorGraph graph{};
    size_t pose_variable_count{0};
    size_t landmark_variable_count{0};
    size_t prior_factor_count{0};
    size_t cone_factor_count{0};
    size_t relative_pose_factor_count{0};
};

// Initializes State and constructs a FactorGraph from trajectory nodes and persistent global landmarks,
// enforcing the configured RelativePoseFactor anti-double-counting policy.
[[nodiscard]] BuiltSlamProblem build_slam_problem(
    const std::vector<odometry::TrajectoryNode>& trajectory,
    const std::vector<mapping::GlobalLandmark>& landmarks,
    const SlamBackendConfig& config = {},
    const slam::State* warm_start_state = nullptr
);

} // namespace estimator

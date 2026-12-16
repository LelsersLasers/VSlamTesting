#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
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
    uint64_t closure_reopt_cooldown_frames{24};
    uint32_t loop_closure_max_iterations{20};

    // Sliding full-rate pose window and historical keyframe striding to bound multi-lap graph complexity.
    size_t max_full_rate_pose_window{360};
    size_t open_loop_sliding_pose_window{180};
    size_t min_open_loop_window_floor{32};
    size_t closed_loop_sliding_pose_window{90};
    size_t historical_keyframe_stride{6};
    size_t max_historical_keyframes{90};
    size_t max_historical_obs_per_landmark{8};
    size_t min_active_pass1_obs_per_landmark{2};
    size_t anchored_gauge_min_landmarks{2};
    bool fix_historical_poses_outside_window{false};
    size_t min_active_pose_index{0};
    utils::Length anchored_landmark_prior_sigma{utils::length(0.05)};
    utils::Length anchored_reobs_sigma_floor{utils::length(0.15)};
    utils::AngularVariance closed_loop_max_yaw_var{utils::angularVariance(2.5e-4)};
    utils::Length closed_loop_window_prior_trans_sigma{utils::length(1.5)};
    utils::Angle closed_loop_window_prior_yaw_sigma{utils::degAngle(15.0)};
    utils::Length relocalization_reset_trans_threshold{utils::length(0.75)};
    utils::Angle relocalization_reset_yaw_threshold{utils::degAngle(4.0)};
    size_t relocalization_anchor_min_matches{2};

    // Huber-gated trailing window parameters for synchronizing trajectory velocity/yaw-rate kinematics.
    utils::Speed max_kinematic_sync_dv{utils::speed(3.5)};
    utils::AngularSpeed max_kinematic_sync_dw{utils::angularSpeed(1.5)};
    size_t kinematic_sync_window_frames{6};
    utils::Speed kinematic_sync_huber_dv{utils::speed(0.60)};
    utils::AngularSpeed kinematic_sync_huber_dw{utils::angularSpeed(0.25)};
    utils::Duration kinematic_sync_min_dt{utils::duration(1.0e-5)};
    utils::Duration kinematic_sync_max_dt{utils::duration(1.0)};

    size_t min_shared_multiview_landmarks{2};
    utils::Length min_multiview_spatial_spread{utils::length(0.60)};

    double huber_cone_threshold{2.2};
    double multipass_huber_threshold{25.0};
    double huber_relative_pose_threshold{3.0};

    uint64_t min_inter_pass_yaw_gate_frames{60};
    utils::Angle max_reobservation_heading_diff{utils::degAngle(35.0)};
    utils::Length excess_range_margin{utils::length(2.5)};
    double excess_range_weight_quad_scale{2.0};
    double single_pass_depth_discount_weight{16.0};
    double multi_pass_depth_discount_weight{0.25};

    bool use_differential_backbone{true};
    utils::Area differential_backbone_min_trans_var{utils::area(0.0064)};
    utils::AngularVariance differential_backbone_min_yaw_var{utils::angularVariance(1.0e-6)};
    utils::AngularVariance differential_backbone_max_yaw_var{utils::angularVariance(4.0e-6)};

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
    utils::Area max_cone_factor_variance{utils::area(6.25)};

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
    const slam::State* warm_start_state = nullptr,
    const std::unordered_map<utils::VariableId, utils::Position2d>* anchored_landmark_positions = nullptr
);

} // namespace estimator

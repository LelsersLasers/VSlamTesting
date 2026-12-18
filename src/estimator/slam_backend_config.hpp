#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>

#include "slam/optimizer.hpp"
#include "slam/state.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace estimator {

// Policy controlling how consecutive active poses are connected by motion / relative-pose factors.
enum class BackboneMode : uint8_t {
    // Disable RelativePoseFactors; rely on PlanarArcMotionFactor and ConstantVelocityMotionFactor.
    None = 0,
    // Insert RelativePoseFactors only on unconstrained/bridge steps to avoid cone double-counting.
    UnconstrainedOnly = 1,
    // Differential-backbone RelativePoseFactors (falls back to UnconstrainedOnly if depth_correlation_rho <= 0).
    DifferentialBackbone = 2,
    // Always insert raw odometry RelativePoseFactors between consecutive active poses.
    AlwaysRaw = 3
};

// Optimization cadence and loop-closure trigger cooldown settings.
struct CadenceConfig {
    uint64_t optimize_every_n_frames{3};
    uint64_t reobservation_min_frame_gap{90};
    uint64_t closure_reopt_cooldown_frames{24};
    uint32_t loop_closure_max_iterations{20};
};

// Sliding-window pose selection, historical keyframe striding, and gauge/anchor prior settings.
struct WindowingConfig {
    size_t max_full_rate_pose_window{360};
    size_t open_loop_sliding_pose_window{180};
    size_t min_open_loop_window_floor{32};
    size_t closed_loop_sliding_pose_window{90};
    size_t historical_keyframe_stride{6};
    size_t max_historical_keyframes{90};
    size_t max_historical_obs_per_landmark{8};
    size_t min_active_pass1_obs_per_landmark{2};
    size_t anchored_gauge_min_landmarks{2};
    utils::Length anchored_landmark_prior_sigma{utils::length(0.05)};
    utils::Length anchored_reobs_sigma_floor{utils::length(0.15)};
    utils::AngularVariance closed_loop_max_yaw_var{utils::angularVariance(2.5e-4)};
    utils::Length closed_loop_window_prior_trans_sigma{utils::length(1.5)};
    utils::Angle closed_loop_window_prior_yaw_sigma{utils::degAngle(15.0)};
    utils::Length anchor_prior_trans_sigma{utils::length(1.0e-4)};
    utils::Angle anchor_prior_yaw_sigma{utils::angle(1.0e-4)};
};

// Post-lap relocalization window-reset thresholds and anchor tracking parameters.
struct RelocalizationConfig {
    utils::Length reset_trans_threshold{utils::length(0.75)};
    utils::Angle reset_yaw_threshold{utils::degAngle(4.0)};
    size_t anchor_min_matches{2};
};

// Huber-gated trailing window parameters for synchronizing trajectory velocity/yaw-rate kinematics.
struct KinematicSyncConfig {
    utils::Speed max_dv{utils::speed(3.5)};
    utils::AngularSpeed max_dw{utils::angularSpeed(1.5)};
    size_t window_frames{6};
    utils::Speed huber_dv{utils::speed(0.60)};
    utils::AngularSpeed huber_dw{utils::angularSpeed(0.25)};
    utils::Duration min_dt{utils::duration(1.0e-5)};
    utils::Duration max_dt{utils::duration(1.0)};
};

// Cone observation covariance conditioning, equicorrelated depth inflation, and reobservation gating.
struct ObservationWeightingConfig {
    double huber_cone_threshold{2.2};
    double multipass_huber_threshold{25.0};
    uint64_t min_inter_pass_yaw_gate_frames{60};
    utils::Angle max_reobservation_heading_diff{utils::degAngle(35.0)};
    utils::Length excess_range_margin{utils::length(2.5)};
    double excess_range_weight_quad_scale{2.0};
    double single_pass_depth_discount_weight{16.0};
    double multi_pass_depth_discount_weight{0.25};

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
};

// Relative-pose backbone and kinematic motion-prior configuration.
struct BackbonePolicyConfig {
    BackboneMode mode{BackboneMode::DifferentialBackbone};
    size_t min_shared_multiview_landmarks{2};
    utils::Length min_multiview_spatial_spread{utils::length(0.60)};
    double huber_relative_pose_threshold{3.0};

    utils::Area differential_min_trans_var{utils::area(0.0064)};
    utils::AngularVariance differential_min_yaw_var{utils::angularVariance(1.0e-6)};
    utils::AngularVariance differential_max_yaw_var{utils::angularVariance(4.0e-6)};

    // Planar circular-arc tangent tightness ($\sigma_{\text{arc}} \le 0$ disables PlanarArcMotionFactors).
    utils::Length planar_arc_lateral_sigma{utils::length(0.005)};

    // Constant-velocity second-difference smoothness sigmas ($\sigma_{\Delta v_x} \le 0$ disables ConstantVelocityMotionFactors).
    utils::Length constant_velocity_lon_sigma{utils::length(0.03)};
    utils::Angle constant_velocity_yaw_sigma{utils::degAngle(1.2)};

    utils::Length fallback_rel_trans_sigma{utils::length(0.25)};
    utils::Angle fallback_rel_yaw_sigma{utils::degAngle(3.5)};
};

// Configuration for factor-graph construction, measurement conditioning, and online optimization.
struct SlamBackendConfig {
    slam::OptimizerConfig optimizer{
        .max_iterations = 8,
        .step_norm_tol = 1.0e-4,
        .relative_cost_tol = 1.0e-4
    };
    CadenceConfig cadence{};
    WindowingConfig windowing{};
    RelocalizationConfig relocalization{};
    KinematicSyncConfig kinematic_sync{};
    ObservationWeightingConfig observation{};
    BackbonePolicyConfig backbone{};
    double marginal_diagonal_reg{1.0e-9};
};

// Runtime phase distinguishing open-loop / Lap-1 graph assembly from post-lap anchored sliding-window tracking.
enum class MappingPhase : uint8_t {
    OpenLoop = 0,
    ClosedLoopAnchored = 1
};

using AnchoredLandmarkMap = std::unordered_map<utils::VariableId, utils::Position2d>;

// Per-solve runtime context supplied by SlamBackend to build_slam_problem (kept strictly separate from static config).
struct SlamBuildContext {
    MappingPhase phase{MappingPhase::OpenLoop};
    size_t min_active_pose_index{0};
    const slam::State* warm_start_state{nullptr};
    const AnchoredLandmarkMap* anchored_landmark_positions{nullptr};

    [[nodiscard]] bool is_closed_loop_anchored() const noexcept {
        return this->phase == MappingPhase::ClosedLoopAnchored &&
               this->warm_start_state != nullptr &&
               !this->warm_start_state->empty();
    }
};

} // namespace estimator

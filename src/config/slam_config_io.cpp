#include "config/slam_config_io.hpp"

#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>

namespace config::detail {

namespace {

[[nodiscard]] slam::SolverMethod parse_solver_method(const std::string& name) {
    if (name == "LevenbergMarquardt") {
        return slam::SolverMethod::LevenbergMarquardt;
    }
    if (name == "GaussNewton") {
        return slam::SolverMethod::GaussNewton;
    }
    throw std::runtime_error(
        std::format(
            "Invalid slam_backend.internal.optimizer.method '{}' (expected 'LevenbergMarquardt' or 'GaussNewton').",
            name
        )
    );
}

[[nodiscard]] estimator::BackboneMode parse_backbone_mode(const std::string& name) {
    if (name == "None") {
        return estimator::BackboneMode::None;
    }
    if (name == "UnconstrainedOnly") {
        return estimator::BackboneMode::UnconstrainedOnly;
    }
    if (name == "DifferentialBackbone") {
        return estimator::BackboneMode::DifferentialBackbone;
    }
    if (name == "AlwaysRaw") {
        return estimator::BackboneMode::AlwaysRaw;
    }
    throw std::runtime_error(
        std::format(
            "Invalid slam_backend.knobs.backbone_mode '{}' (expected 'None', 'UnconstrainedOnly', 'DifferentialBackbone', or 'AlwaysRaw').",
            name
        )
    );
}

[[nodiscard]] estimator::BackboneMode parse_legacy_backbone_mode(
    const std::string& policy_name,
    bool use_differential_backbone
) {
    if (policy_name == "Never") {
        return estimator::BackboneMode::None;
    }
    if (policy_name == "UnconstrainedPosesOnly") {
        return use_differential_backbone
            ? estimator::BackboneMode::DifferentialBackbone
            : estimator::BackboneMode::UnconstrainedOnly;
    }
    if (policy_name == "Always") {
        return use_differential_backbone
            ? estimator::BackboneMode::DifferentialBackbone
            : estimator::BackboneMode::AlwaysRaw;
    }
    throw std::runtime_error(
        std::format(
            "Invalid slam_backend.knobs.relative_pose_policy '{}' (expected 'Never', 'UnconstrainedPosesOnly', or 'Always').",
            policy_name
        )
    );
}

} // namespace

void load_slam_backend_config(MapReader& top, SystemConfig& cfg) {
    top.read_tiered_section(
        "slam_backend",
        [&](MapReader& k) {
            auto& sb = cfg.slam_backend;
            if (k.has_key("backbone_mode")) {
                std::string backbone_mode_str;
                k.read_scalar("backbone_mode", backbone_mode_str);
                sb.backbone.mode = parse_backbone_mode(backbone_mode_str);
            } else {
                std::string policy_str = "UnconstrainedPosesOnly";
                k.read_scalar("relative_pose_policy", policy_str);
                bool use_diff_backbone = true;
                k.read_scalar("use_differential_backbone", use_diff_backbone);
                sb.backbone.mode = parse_legacy_backbone_mode(policy_str, use_diff_backbone);
            }
            k.read_scalar_gt("optimize_every_n_frames", sb.cadence.optimize_every_n_frames, uint64_t{0});
            k.read_scalar_gt(
                "closure_reopt_cooldown_frames",
                sb.cadence.closure_reopt_cooldown_frames,
                uint64_t{0}
            );
            k.read_scalar_gt(
                "loop_closure_max_iterations",
                sb.cadence.loop_closure_max_iterations,
                uint32_t{0}
            );
            k.read_scalar_ge("max_full_rate_pose_window", sb.windowing.max_full_rate_pose_window, size_t{0});
            k.read_scalar_gt(
                "open_loop_sliding_pose_window",
                sb.windowing.open_loop_sliding_pose_window,
                size_t{0}
            );
            k.read_scalar_gt(
                "closed_loop_sliding_pose_window",
                sb.windowing.closed_loop_sliding_pose_window,
                size_t{0}
            );
            k.read_scalar_gt(
                "historical_keyframe_stride",
                sb.windowing.historical_keyframe_stride,
                size_t{0}
            );
            k.read_scalar_gt(
                "max_historical_keyframes",
                sb.windowing.max_historical_keyframes,
                size_t{0}
            );
            k.read_scalar_ge("huber_cone_threshold_sigma", sb.observation.huber_cone_threshold, 0.0);
            k.read_scalar_ge(
                "multipass_huber_threshold_sigma",
                sb.observation.multipass_huber_threshold,
                0.0
            );
            k.read_scalar_ge(
                "huber_relative_pose_threshold_sigma",
                sb.backbone.huber_relative_pose_threshold,
                0.0
            );
        },
        [&](MapReader& in) {
            auto& sb = cfg.slam_backend;
            in.read_section("optimizer", [&](MapReader& o) {
                auto& oc = sb.optimizer;
                std::string method_str = "LevenbergMarquardt";
                o.read_scalar("method", method_str);
                oc.method = parse_solver_method(method_str);
                o.read_scalar_gt("max_iterations", oc.max_iterations, uint32_t{0});
                o.read_scalar_gt("max_lm_trials", oc.max_lm_trials, uint32_t{0});
                o.read_scalar_gt("gradient_inf_tol", oc.gradient_inf_tol, 0.0);
                o.read_scalar_gt("step_norm_tol", oc.step_norm_tol, 0.0);
                o.read_scalar_gt("relative_cost_tol", oc.relative_cost_tol, 0.0);
                o.read_scalar_gt("initial_lambda", oc.initial_lambda, 0.0);
                o.read_scalar_gt("min_lambda", oc.min_lambda, 0.0);
                o.read_scalar_gt("max_lambda", oc.max_lambda, 0.0);
                if (oc.min_lambda > oc.max_lambda) {
                    throw std::runtime_error(
                        "slam_backend.internal.optimizer.min_lambda must be <= max_lambda."
                    );
                }
                o.read_scalar_gt("diagonal_damping_floor", oc.diagonal_damping_floor, 0.0);
                o.read_scalar_ge("gauss_newton_reg_floor", oc.gauss_newton_reg_floor, 0.0);
                o.read_scalar_gt("lm_initial_nu", oc.lm_initial_nu, 1.0);
                o.read_scalar_gt("lm_nu_growth_factor", oc.lm_nu_growth_factor, 1.0);
                o.read_scalar_range("lm_min_shrink_factor", oc.lm_min_shrink_factor, 0.01, 1.0);
                o.read_scalar_gt("lm_inflated_lambda_factor", oc.lm_inflated_lambda_factor, 1.0);
            });

            in.read_scalar_gt(
                "min_open_loop_window_floor",
                sb.windowing.min_open_loop_window_floor,
                size_t{0}
            );
            in.read_scalar_gt(
                "max_historical_obs_per_landmark",
                sb.windowing.max_historical_obs_per_landmark,
                size_t{0}
            );
            in.read_scalar_gt(
                "min_active_pass1_obs_per_landmark",
                sb.windowing.min_active_pass1_obs_per_landmark,
                size_t{0}
            );
            in.read_scalar_gt(
                "anchored_gauge_min_landmarks",
                sb.windowing.anchored_gauge_min_landmarks,
                size_t{0}
            );
            in.read_length_gt_m(
                "anchored_landmark_prior_sigma_m",
                sb.windowing.anchored_landmark_prior_sigma
            );
            in.read_length_ge_m(
                "anchored_reobs_sigma_floor_m",
                sb.windowing.anchored_reobs_sigma_floor
            );
            in.read_angular_var_gt_rad2(
                "closed_loop_max_yaw_var_rad2",
                sb.windowing.closed_loop_max_yaw_var
            );
            in.read_length_gt_m(
                "closed_loop_window_prior_trans_sigma_m",
                sb.windowing.closed_loop_window_prior_trans_sigma
            );
            in.read_deg_angle_gt(
                "closed_loop_window_prior_yaw_sigma_deg",
                sb.windowing.closed_loop_window_prior_yaw_sigma
            );
            in.read_length_gt_m(
                "relocalization_reset_trans_threshold_m",
                sb.relocalization.reset_trans_threshold
            );
            in.read_deg_angle_gt(
                "relocalization_reset_yaw_threshold_deg",
                sb.relocalization.reset_yaw_threshold
            );
            in.read_scalar_gt(
                "relocalization_anchor_min_matches",
                sb.relocalization.anchor_min_matches,
                size_t{0}
            );
            in.read_speed_gt_mps("max_kinematic_sync_dv_mps", sb.kinematic_sync.max_dv);
            in.read_ang_speed_gt_radps("max_kinematic_sync_dw_radps", sb.kinematic_sync.max_dw);
            in.read_scalar_gt(
                "kinematic_sync_window_frames",
                sb.kinematic_sync.window_frames,
                size_t{0}
            );
            in.read_speed_gt_mps("kinematic_sync_huber_dv_mps", sb.kinematic_sync.huber_dv);
            in.read_ang_speed_gt_radps("kinematic_sync_huber_dw_radps", sb.kinematic_sync.huber_dw);
            in.read_duration_gt_s("kinematic_sync_min_dt_s", sb.kinematic_sync.min_dt);
            in.read_duration_gt_s("kinematic_sync_max_dt_s", sb.kinematic_sync.max_dt);
            if (sb.kinematic_sync.min_dt > sb.kinematic_sync.max_dt) {
                throw std::runtime_error(
                    "slam_backend.internal.kinematic_sync_min_dt_s must be <= kinematic_sync_max_dt_s."
                );
            }
            in.read_scalar_gt(
                "min_shared_multiview_landmarks",
                sb.backbone.min_shared_multiview_landmarks,
                size_t{0}
            );
            in.read_length_gt_m(
                "min_multiview_spatial_spread_m",
                sb.backbone.min_multiview_spatial_spread
            );
            in.read_scalar_ge(
                "min_inter_pass_yaw_gate_frames",
                sb.observation.min_inter_pass_yaw_gate_frames,
                uint64_t{0}
            );
            in.read_length_ge_m("excess_range_margin_m", sb.observation.excess_range_margin);
            in.read_scalar_ge(
                "excess_range_weight_quad_scale_inv_m2",
                sb.observation.excess_range_weight_quad_scale,
                0.0
            );
            in.read_scalar_gt(
                "single_pass_depth_discount_weight",
                sb.observation.single_pass_depth_discount_weight,
                0.0
            );
            in.read_scalar_gt(
                "multi_pass_depth_discount_weight",
                sb.observation.multi_pass_depth_discount_weight,
                0.0
            );
            in.read_area_gt_m2(
                "differential_backbone_min_trans_var_m2",
                sb.backbone.differential_min_trans_var
            );
            in.read_angular_var_gt_rad2(
                "differential_backbone_min_yaw_var_rad2",
                sb.backbone.differential_min_yaw_var
            );
            in.read_angular_var_gt_rad2(
                "differential_backbone_max_yaw_var_rad2",
                sb.backbone.differential_max_yaw_var
            );
            if (sb.backbone.differential_min_yaw_var > sb.backbone.differential_max_yaw_var) {
                throw std::runtime_error(
                    "slam_backend.internal.differential_backbone_min_yaw_var_rad2 must be <= max_yaw_var_rad2."
                );
            }
            in.read_length_gt_m("anchor_prior_trans_sigma_m", sb.windowing.anchor_prior_trans_sigma);
            in.read_rad_angle_gt("anchor_prior_yaw_sigma_rad", sb.windowing.anchor_prior_yaw_sigma);
            in.read_length_ge_m("planar_arc_lateral_sigma_m", sb.backbone.planar_arc_lateral_sigma);
            in.read_length_ge_m(
                "constant_velocity_lon_sigma_m",
                sb.backbone.constant_velocity_lon_sigma
            );
            in.read_deg_angle_ge(
                "constant_velocity_yaw_sigma_deg",
                sb.backbone.constant_velocity_yaw_sigma
            );
            in.read_scalar_ge("depth_correlation_rho", sb.observation.depth_correlation_rho, 0.0);
            in.read_scalar_gt(
                "max_correlated_depth_frames",
                sb.observation.max_correlated_depth_frames,
                size_t{0}
            );
            in.read_scalar_ge("marginal_diagonal_reg", sb.marginal_diagonal_reg, 0.0);
        }
    );
}

} // namespace config::detail

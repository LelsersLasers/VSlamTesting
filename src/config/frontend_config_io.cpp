#include "config/frontend_config_io.hpp"

#include <cstdint>
#include <stdexcept>

namespace config::detail {

void load_tracking_config(MapReader& top, SystemConfig& cfg) {
    top.read_tiered_section(
        "tracking",
        [&](MapReader& k) {
            auto& t = cfg.cone_tracker;
            k.read_scalar_gt("mahalanobis_gate_sigma", t.association.mahalanobis_gate, 0.0);
            k.read_length_gt_m("max_association_distance_m", t.max_association_distance);
            k.read_scalar_gt("min_hits_to_confirm", t.min_hits_to_confirm, uint32_t{0});
            k.read_scalar_gt("max_tentative_misses_frames", t.max_tentative_misses, uint32_t{0});
            k.read_scalar_gt("misses_to_lost_frames", t.misses_to_lost, uint32_t{0});
            k.read_scalar_gt("max_lost_misses_frames", t.max_lost_misses, uint32_t{0});
            k.read_scalar_gt("max_out_of_fov_misses_frames", t.max_out_of_fov_misses, uint32_t{0});
            k.read_speed_ge_mps("default_ego_forward_speed_mps", t.default_ego_forward_speed);
        },
        [&](MapReader& in) {
            auto& t = cfg.cone_tracker;
            in.read_scalar_ge(
                "ambiguous_mahalanobis_margin_sigma",
                t.association.ambiguous_mahalanobis_margin,
                0.0
            );
            in.read_length_ge_m(
                "min_ambiguous_observation_separation_m",
                t.association.min_ambiguous_col_separation
            );
            in.read_scalar_ge("tentative_state_cost_bias", t.tentative_state_cost_bias, 0.0);
            in.read_scalar_ge("lost_state_cost_bias", t.lost_state_cost_bias, 0.0);
            in.read_scalar_gt(
                "min_hits_for_initial_velocity",
                t.min_hits_for_initial_velocity,
                uint32_t{0}
            );
            in.read_speed_gt_mps("initial_velocity_sigma_mps", t.initial_velocity_sigma);
            in.read_accel_gt_mps2("longitudinal_accel_sigma_mps2", t.longitudinal_accel_sigma);
            in.read_accel_gt_mps2("lateral_accel_sigma_mps2", t.lateral_accel_sigma);
            in.read_ang_accel_ge_radps2("yaw_accel_sigma_radps2", t.yaw_accel_sigma);
            in.read_ang_speed_ge_radps("yaw_rate_sigma_radps", t.yaw_rate_sigma);
            in.read_duration_gt_s("maneuver_correlation_time_s", t.maneuver_correlation_time);
            in.read_area_ge_m2(
                "position_process_variance_floor_m2",
                t.position_process_variance_floor
            );
            in.read_scalar_range("coasting_velocity_damping", t.coasting_velocity_damping, 0.0, 1.0);
            in.read_duration_gt_s("min_prediction_dt_s", t.min_prediction_dt);
            in.read_duration_gt_s("max_prediction_dt_s", t.max_prediction_dt);
            if (t.min_prediction_dt > t.max_prediction_dt) {
                throw std::runtime_error(
                    "tracking.internal.min_prediction_dt_s must be <= max_prediction_dt_s."
                );
            }
            in.read_length_ge_m("fov_min_x_margin_m", t.fov_min_x_margin);
            in.read_deg_angle_ge("fov_half_angle_margin_deg", t.fov_half_angle_margin);
        }
    );
}

void load_odometry_config(MapReader& top, SystemConfig& cfg) {
    top.read_section("odometry", [&](MapReader& r) {
        r.read_tiered_section(
            "filter",
            [&](MapReader& k) {
                auto& o = cfg.odometry;
                auto& v = o.velocity;
                k.read_scalar_gt("max_degraded_frames", o.max_degraded_frames, uint32_t{0});
                k.read_duration_gt_s("yaw_rate_smoothing_tau_s", v.yaw_rate_smoothing_tau);
                k.read_accel_gt_mps2("max_longitudinal_accel_mps2", v.max_longitudinal_accel);
                k.read_scalar_gt("nominal_frame_rate_hz", v.nominal_frame_rate_hz, 0.0);
            },
            [&](MapReader& in) {
                auto& o = cfg.odometry;
                auto& v = o.velocity;
                in.read_scalar_range("coasting_velocity_damping", v.coasting_velocity_damping, 0.0, 1.0);
                in.read_scalar_range(
                    "weak_geometry_smoothing_factor",
                    v.weak_geometry_smoothing_factor,
                    0.0,
                    1.0
                );
                in.read_scalar_range("speed_filter_alpha", v.speed_filter_alpha, 0.0, 1.0);
                in.read_scalar_ge("speed_filter_beta", v.speed_filter_beta, 0.0);
                in.read_scalar_range("accel_damping", v.accel_damping, 0.0, 1.0);
                in.read_speed_gt_mps("speed_innovation_huber_mps", v.speed_innovation_huber);
                in.read_duration_gt_s("min_step_dt_s", o.min_step_dt);
                in.read_duration_gt_s("max_step_dt_s", o.max_step_dt);
                if (o.min_step_dt > o.max_step_dt) {
                    throw std::runtime_error(
                        "odometry.filter.internal.min_step_dt_s must be <= max_step_dt_s."
                    );
                }
                in.read_length_ge_m("standstill_deadband_m", v.standstill_deadband);
            }
        );

        r.read_tiered_section(
            "registration",
            [&](MapReader& k) {
                auto& rc = cfg.odometry.registration;
                k.read_scalar_gt("min_inliers", rc.consensus.min_inliers, size_t{0});
                k.read_scalar_gt(
                    "min_well_constrained_inliers",
                    rc.consensus.min_well_constrained_inliers,
                    size_t{0}
                );
                k.read_length_gt_m("max_registration_range_m", rc.filter.max_registration_range);
                k.read_scalar_gt("inlier_mahalanobis_gate_sigma", rc.consensus.inlier_mahalanobis_gate, 0.0);
                k.read_speed_gt_mps("max_plausible_speed_mps", rc.observability.max_plausible_speed);
                k.read_ang_speed_gt_radps(
                    "max_plausible_yaw_rate_radps",
                    rc.observability.max_plausible_yaw_rate
                );
            },
            [&](MapReader& in) {
                auto& rc = cfg.odometry.registration;
                in.read_scalar_gt(
                    "max_consensus_candidates",
                    rc.consensus.max_consensus_candidates,
                    size_t{0}
                );
                in.read_scalar_gt(
                    "min_track_consecutive_hits",
                    rc.filter.min_track_consecutive_hits,
                    uint32_t{0}
                );
                in.read_length_gt_m("min_pair_baseline_m", rc.consensus.min_pair_baseline);
                in.read_length_gt_m(
                    "max_pair_distance_mismatch_m",
                    rc.consensus.max_pair_distance_mismatch
                );
                in.read_length_gt_m("min_spatial_spread_m", rc.observability.min_spatial_spread);
                in.read_length_ge_m(
                    "nonholonomic_lateral_sigma_m",
                    rc.solver.nonholonomic_lateral_sigma
                );
                in.read_length_gt_m("longitudinal_depth_scale_m", rc.pitch.longitudinal_depth_scale);
                in.read_curvature_ge_inv_m(
                    "pitch_coupling_sigma_inv_m",
                    rc.pitch.pitch_coupling_sigma
                );
                in.read_length_ge_m(
                    "min_pitch_decoupling_depth_span_m",
                    rc.pitch.min_pitch_decoupling_depth_span
                );
                in.read_length_gt_m(
                    "pitch_decoupling_huber_threshold_m",
                    rc.pitch.pitch_decoupling_huber_threshold
                );
                in.read_length_ge_m("pitch_decoupling_min_depth_m", rc.pitch.pitch_decoupling_min_depth);
                in.read_scalar_ge(
                    "pitch_decoupling_depth_noise_scale",
                    rc.pitch.pitch_decoupling_depth_noise_scale,
                    0.0
                );
                in.read_scalar_gt(
                    "pitch_decoupling_min_correspondences",
                    rc.pitch.pitch_decoupling_min_correspondences,
                    size_t{0}
                );
                in.read_scalar_gt(
                    "pitch_decoupling_irls_iterations",
                    rc.pitch.pitch_decoupling_irls_iterations,
                    uint32_t{0}
                );
                in.read_scalar_ge("pitch_polish_dx_anchor_info", rc.pitch.pitch_polish_dx_anchor_info, 0.0);
                in.read_scalar_gt(
                    "consensus_mahalanobis_gate_sigma",
                    rc.consensus.consensus_mahalanobis_gate,
                    0.0
                );
                in.read_scalar_gt("huber_threshold_sigma", rc.solver.huber_threshold, 0.0);
                in.read_scalar_range("min_inlier_ratio", rc.consensus.min_inlier_ratio, 0.0, 1.0);
                in.read_scalar_gt(
                    "min_candidates_for_inlier_ratio_check",
                    rc.consensus.min_candidates_for_inlier_ratio_check,
                    size_t{0}
                );
                in.read_scalar_gt("max_iterations", rc.solver.max_iterations, uint32_t{0});
                in.read_scalar_gt("convergence_step_tol", rc.solver.convergence_step_tol, 0.0);
                in.read_scalar_gt("lm_initial_damping", rc.solver.lm_initial_damping, 0.0);
                in.read_scalar_gt("lm_min_damping", rc.solver.lm_min_damping, 0.0);
                in.read_scalar_gt("lm_max_damping", rc.solver.lm_max_damping, 0.0);
                if (rc.solver.lm_min_damping > rc.solver.lm_max_damping) {
                    throw std::runtime_error(
                        "odometry.registration.internal.lm_min_damping must be <= lm_max_damping."
                    );
                }
                in.read_scalar_gt("lm_damping_decrease_factor", rc.solver.lm_damping_decrease_factor, 0.0);
                in.read_scalar_gt("lm_damping_increase_factor", rc.solver.lm_damping_increase_factor, 1.0);
                in.read_scalar_gt("max_condition_number", rc.observability.max_condition_number, 1.0);
                in.read_scalar_gt("weak_condition_number", rc.observability.weak_condition_number, 1.0);
                in.read_scalar_ge(
                    "shared_trans_fraction_sigma",
                    rc.observability.shared_trans_fraction_sigma,
                    0.0
                );
                in.read_scalar_ge(
                    "shared_lateral_step_fraction",
                    rc.observability.shared_lateral_step_fraction,
                    0.0
                );
                in.read_length_ge_m(
                    "shared_trans_floor_sigma_m",
                    rc.observability.shared_trans_floor_sigma
                );
                in.read_deg_angle_ge(
                    "shared_yaw_floor_sigma_deg",
                    rc.observability.shared_yaw_floor_sigma
                );
                in.read_scalar_range("tentative_track_weight", rc.filter.tentative_track_weight, 0.0, 1.0);
            }
        );
    });
}

} // namespace config::detail

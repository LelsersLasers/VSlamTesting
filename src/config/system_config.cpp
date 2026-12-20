#include "config/system_config.hpp"

#include <format>
#include <stdexcept>
#include <string>

#include "config/frontend_config_io.hpp"
#include "config/mapping_config_io.hpp"
#include "config/perception_config_io.hpp"
#include "config/planning_config_io.hpp"
#include "config/slam_config_io.hpp"
#include "config/ui_config_io.hpp"
#include "config/yaml_reader.hpp"
#include "utils/quantities.hpp"

namespace config {

namespace {

// Cross-field invariant validation across loaded subsystem configs.
void validate_cross_field_invariants(const SystemConfig& cfg) {
    const auto& ex = cfg.global_map.existence;
    if (ex.min_log_odds >= ex.reject_log_odds ||
        ex.reject_log_odds >= ex.confirm_log_odds ||
        ex.reject_log_odds >= ex.prior_log_odds + ex.hit_log_odds ||
        ex.confirm_log_odds > ex.far_only_max_log_odds ||
        ex.far_only_max_log_odds > ex.max_log_odds ||
        ex.prior_log_odds >= ex.max_log_odds) {
        throw std::runtime_error(
            "global_mapping.internal.existence log-odds bounds are inconsistently ordered."
        );
    }
    if (utils::siValue(ex.close_corroboration_max_range) > utils::siValue(ex.far_only_min_range) ||
        utils::siValue(ex.confirmed_verification_min_range) >
            utils::siValue(ex.confirmed_verification_max_range) ||
        utils::siValue(ex.chassis_footprint_min_x) > utils::siValue(ex.chassis_footprint_max_x)) {
        throw std::runtime_error(
            "global_mapping.internal.existence corroboration/verification/chassis range bounds are invalid."
        );
    }
}

} // namespace

SystemConfig load_system_config(const YAML::Node& root, ConfigLoadMode mode) {
    if (!root.IsDefined() || root.IsNull() || !root.IsMap()) {
        throw std::runtime_error("Top-level system configuration must be a YAML mapping.");
    }

    SystemConfig cfg{};
    detail::MapReader top(root, "", mode);

    // 1. Runtime (Engineering Knobs)
    top.read_section("runtime", [&](detail::MapReader& r) {
        r.read_scalar("default_video_path", cfg.runtime.default_video_path);
        r.read_scalar("default_camera_config_path", cfg.runtime.default_camera_config_path);
        r.read_scalar_gt("fallback_fps_hz", cfg.runtime.fallback_fps_hz, 0.0);
        r.read_scalar_gt("latency_window_frames", cfg.runtime.latency_window_frames, size_t{0});
        r.read_scalar_range(
            "latency_budget_warning_ratio",
            cfg.runtime.latency_budget_warning_ratio,
            0.05,
            1.0
        );
    });
    cfg.ui.latency_window_frames = cfg.runtime.latency_window_frames;
    cfg.ui.latency_budget_warning_ratio = cfg.runtime.latency_budget_warning_ratio;

    // 2. Physical Constants
    top.read_section("physical_constants", [&](detail::MapReader& r) {
        r.read_section("cones", [&](detail::MapReader& c) {
            c.read_length_gt_m("small_height_m", cfg.cone_geometry.small_height);
            c.read_length_gt_m("small_base_radius_m", cfg.cone_geometry.small_base_radius);
            c.read_length_gt_m("big_orange_height_m", cfg.cone_geometry.big_orange_height);
            c.read_length_gt_m("big_orange_base_radius_m", cfg.cone_geometry.big_orange_base_radius);
        });
    });
    cfg.local_mapper.cone_geometry = cfg.cone_geometry;
    cfg.global_map.cone_geometry = cfg.cone_geometry;
    cfg.ui.cone_geometry = cfg.cone_geometry;

    // 3. Shared Cross-Subsystem Parameters
    top.read_section("shared", [&](detail::MapReader& r) {
        uint64_t reobs_gap = cfg.global_map.reobservation_min_frame_gap;
        uint64_t closed_hold = cfg.global_map.closed_loop_hold_frames;
        uint64_t track_lock = cfg.global_map.recent_track_lock_frames;
        utils::Angle max_heading = cfg.global_map.max_inter_pass_heading_diff;
        r.read_scalar_gt("reobservation_min_frame_gap_frames", reobs_gap, uint64_t{0});
        r.read_scalar_gt("closed_loop_hold_frames", closed_hold, uint64_t{0});
        r.read_scalar_gt("recent_track_lock_frames", track_lock, uint64_t{0});
        r.read_deg_angle_gt("max_inter_pass_heading_diff_deg", max_heading);

        cfg.global_map.reobservation_min_frame_gap = reobs_gap;
        cfg.loop_closure.reobservation_min_frame_gap = reobs_gap;
        cfg.slam_backend.cadence.reobservation_min_frame_gap = reobs_gap;

        cfg.global_map.closed_loop_hold_frames = closed_hold;
        cfg.loop_closure.closed_loop_hold_frames = closed_hold;

        cfg.global_map.recent_track_lock_frames = track_lock;
        cfg.loop_closure.recent_track_lock_frames = track_lock;

        cfg.global_map.max_inter_pass_heading_diff = max_heading;
        cfg.loop_closure.max_candidate_heading_diff = max_heading;
        cfg.slam_backend.observation.max_reobservation_heading_diff = max_heading;

        r.read_section("color_matching", [&](detail::MapReader& cm) {
            utils::ColorMatchConfig color_cfg{};
            cm.read_scalar_ge("unknown_color_penalty", color_cfg.unknown_color_penalty, 0.0);
            cm.read_scalar_ge("orange_variant_penalty", color_cfg.orange_variant_penalty, 0.0);
            cm.read_scalar_ge(
                "low_confidence_color_mismatch_penalty",
                color_cfg.low_confidence_color_mismatch_penalty,
                0.0
            );
            cm.read_scalar_range(
                "confident_color_threshold",
                color_cfg.confident_color_threshold,
                0.0,
                1.0
            );
            cm.read_scalar_ge("min_color_evidence_weight", color_cfg.min_color_evidence_weight, 0.0);

            cfg.cone_tracker.color_match = color_cfg;
            cfg.global_map.color_match = color_cfg;
        });

        r.read_section("cone_noise_model", [&](detail::MapReader& nm) {
            camera::ConeNoiseModelConfig noise_cfg = cfg.odometry.registration.noise_model;
            nm.read_length_ge_m("longitudinal_sigma_floor_m", noise_cfg.longitudinal_sigma_floor);
            nm.read_length_ge_m("lateral_sigma_floor_m", noise_cfg.lateral_sigma_floor);
            nm.read_scalar_ge(
                "uncorrelated_radial_lateral_weight",
                noise_cfg.uncorrelated_radial_lateral_weight,
                0.0
            );
            nm.read_area_gt_m2("max_observation_variance_m2", noise_cfg.max_observation_variance);

            cfg.odometry.registration.noise_model = noise_cfg;
            cfg.slam_backend.observation.cone_longitudinal_sigma_floor =
                noise_cfg.longitudinal_sigma_floor;
            cfg.slam_backend.observation.cone_lateral_sigma_floor =
                noise_cfg.lateral_sigma_floor;
            cfg.slam_backend.observation.uncorrelated_radial_lateral_weight =
                noise_cfg.uncorrelated_radial_lateral_weight;
            cfg.slam_backend.observation.max_cone_factor_variance =
                noise_cfg.max_observation_variance;
        });

        r.read_section("landmark_fusion", [&](detail::MapReader& lf) {
            double info_gain = cfg.global_map.repeated_observation_information_gain;
            utils::Length min_sigma = cfg.global_map.min_landmark_positional_sigma;
            lf.read_scalar_range("repeated_observation_information_gain", info_gain, 0.01, 1.0);
            lf.read_length_ge_m("min_landmark_positional_sigma_m", min_sigma);

            cfg.global_map.repeated_observation_information_gain = info_gain;
            cfg.global_map.min_landmark_positional_sigma = min_sigma;
            cfg.slam_backend.observation.repeated_observation_information_gain = info_gain;
            cfg.slam_backend.observation.min_landmark_positional_sigma = min_sigma;
        });

        r.read_section("fallback_relative_pose", [&](detail::MapReader& fp) {
            utils::Length trans_sigma = cfg.odometry.coasting_trans_sigma_per_frame;
            utils::Angle yaw_sigma = cfg.odometry.coasting_yaw_sigma_per_frame;
            fp.read_length_gt_m("trans_sigma_m", trans_sigma);
            fp.read_deg_angle_gt("yaw_sigma_deg", yaw_sigma);

            cfg.odometry.coasting_trans_sigma_per_frame = trans_sigma;
            cfg.odometry.coasting_yaw_sigma_per_frame = yaw_sigma;
            cfg.slam_backend.backbone.fallback_rel_trans_sigma = trans_sigma;
            cfg.slam_backend.backbone.fallback_rel_yaw_sigma = yaw_sigma;
        });
    });

    // 4-12. Per-subsystem tiered (knobs + internal) config loaders
    detail::load_perception_config(top, cfg);
    detail::load_local_mapping_config(top, cfg);
    detail::load_tracking_config(top, cfg);
    detail::load_odometry_config(top, cfg);
    detail::load_global_mapping_config(top, cfg);
    detail::load_loop_closure_config(top, cfg);
    detail::load_slam_backend_config(top, cfg);
    detail::load_planning_config(top, cfg);
    detail::load_ui_config(top, cfg);

    top.finish();
    validate_cross_field_invariants(cfg);
    return cfg;
}

SystemConfig load_system_config(const std::filesystem::path& yaml_path, ConfigLoadMode mode) {
    if (!std::filesystem::exists(yaml_path)) {
        throw std::runtime_error(
            std::format("System configuration file not found: '{}'", yaml_path.string())
        );
    }
    const YAML::Node root = YAML::LoadFile(yaml_path.string());
    return load_system_config(root, mode);
}

} // namespace config

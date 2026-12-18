#include "config/system_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>

#include "utils/quantities.hpp"

namespace config {

namespace {

// Strict YAML map reader that tracks visited keys, rejects unknown keys, and enforces required keys in Strict mode.
class MapReader {
public:
    MapReader(const YAML::Node& node, std::string path, ConfigLoadMode mode)
        : node_(node), path_(std::move(path)), mode_(mode) {
        if (this->node_.IsDefined() && !this->node_.IsNull() && !this->node_.IsMap()) {
            throw std::runtime_error(
                std::format("Config path '{}' must be a YAML mapping.", this->path_)
            );
        }
    }

    [[nodiscard]] std::string child_path(std::string_view key) const {
        if (this->path_.empty()) {
            return std::string(key);
        }
        return std::format("{}.{}", this->path_, key);
    }

    [[nodiscard]] bool has_key(std::string_view key) const {
        return this->node_.IsDefined() && this->node_.IsMap() &&
               this->node_[std::string(key)].IsDefined() &&
               !this->node_[std::string(key)].IsNull();
    }

    template <typename T>
    void read_scalar(std::string_view key, T& target) {
        const std::string key_str(key);
        this->visited_.insert(key_str);
        if (!this->node_.IsDefined() || this->node_.IsNull()) {
            if (this->mode_ == ConfigLoadMode::Strict) {
                throw std::runtime_error(
                    std::format("Missing required config key '{}'.", this->child_path(key))
                );
            }
            return;
        }
        const YAML::Node child = this->node_[key_str];
        if (!child.IsDefined() || child.IsNull()) {
            if (this->mode_ == ConfigLoadMode::Strict) {
                throw std::runtime_error(
                    std::format("Missing required config key '{}'.", this->child_path(key))
                );
            }
            return;
        }
        try {
            target = child.as<T>();
        } catch (const YAML::Exception& ex) {
            throw std::runtime_error(
                std::format("Invalid value for '{}': {}", this->child_path(key), ex.what())
            );
        }
    }

    void read_length_m(std::string_view key, utils::Length& target) {
        double v = utils::siValue(target);
        this->read_scalar(key, v);
        target = utils::length(v);
    }

    void read_area_m2(std::string_view key, utils::Area& target) {
        double v = utils::siValue(target);
        this->read_scalar(key, v);
        target = utils::area(v);
    }

    void read_deg_angle(std::string_view key, utils::Angle& target) {
        double v = utils::degValue(target);
        this->read_scalar(key, v);
        target = utils::Angle{utils::degAngle(v)};
    }

    void read_rad_angle(std::string_view key, utils::Angle& target) {
        double v = utils::siValue(target);
        this->read_scalar(key, v);
        target = utils::angle(v);
    }

    void read_angular_var_rad2(std::string_view key, utils::AngularVariance& target) {
        double v = utils::siValue(target);
        this->read_scalar(key, v);
        target = utils::angularVariance(v);
    }

    void read_speed_mps(std::string_view key, utils::Speed& target) {
        double v = utils::siValue(target);
        this->read_scalar(key, v);
        target = utils::speed(v);
    }

    void read_accel_mps2(std::string_view key, utils::Acceleration& target) {
        double v = utils::siValue(target);
        this->read_scalar(key, v);
        target = utils::acceleration(v);
    }

    void read_ang_speed_radps(std::string_view key, utils::AngularSpeed& target) {
        double v = utils::siValue(target);
        this->read_scalar(key, v);
        target = utils::angularSpeed(v);
    }

    void read_ang_accel_radps2(std::string_view key, utils::AngularAcceleration& target) {
        double v = utils::siValue(target);
        this->read_scalar(key, v);
        target = utils::angularAcceleration(v);
    }

    void read_curvature_inv_m(std::string_view key, utils::Curvature& target) {
        double v = utils::siValue(target);
        this->read_scalar(key, v);
        target = utils::curvature(v);
    }

    void read_duration_s(std::string_view key, utils::Duration& target) {
        double v = utils::siValue(target);
        this->read_scalar(key, v);
        target = utils::duration(v);
    }

    template <typename Fn>
    void read_section(std::string_view key, Fn&& fn) {
        const std::string key_str(key);
        this->visited_.insert(key_str);
        const std::string full = this->child_path(key);
        if (!this->node_.IsDefined() || this->node_.IsNull()) {
            if (this->mode_ == ConfigLoadMode::Strict) {
                throw std::runtime_error(
                    std::format("Missing required config section '{}'.", full)
                );
            }
            return;
        }
        const YAML::Node child = this->node_[key_str];
        if (!child.IsDefined() || child.IsNull()) {
            if (this->mode_ == ConfigLoadMode::Strict) {
                throw std::runtime_error(
                    std::format("Missing required config section '{}'.", full)
                );
            }
            return;
        }
        MapReader sub(child, full, this->mode_);
        fn(sub);
        sub.finish();
    }

    void finish() const {
        if (!this->node_.IsDefined() || this->node_.IsNull() || !this->node_.IsMap()) {
            return;
        }
        for (const auto& kv : this->node_) {
            const std::string key = kv.first.as<std::string>();
            if (!this->visited_.contains(key)) {
                throw std::runtime_error(
                    std::format("Unknown config key '{}'.", this->child_path(key))
                );
            }
        }
    }

private:
    YAML::Node node_;
    std::string path_;
    ConfigLoadMode mode_;
    std::unordered_set<std::string> visited_{};
};

void read_hsv_range(MapReader& r, perception::HsvRange& band) {
    r.read_scalar("h_min", band.h_min);
    r.read_scalar("s_min", band.s_min);
    r.read_scalar("v_min", band.v_min);
    r.read_scalar("h_max", band.h_max);
    r.read_scalar("s_max", band.s_max);
    r.read_scalar("v_max", band.v_max);
}

[[nodiscard]] slam::SolverMethod parse_solver_method(const std::string& name) {
    if (name == "LevenbergMarquardt") {
        return slam::SolverMethod::LevenbergMarquardt;
    }
    if (name == "GaussNewton") {
        return slam::SolverMethod::GaussNewton;
    }
    throw std::runtime_error(
        std::format("Invalid slam_backend.optimizer.method '{}' (expected 'LevenbergMarquardt' or 'GaussNewton').", name)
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
            "Invalid slam_backend.backbone_mode '{}' (expected 'None', 'UnconstrainedOnly', 'DifferentialBackbone', or 'AlwaysRaw').",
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
            "Invalid slam_backend.relative_pose_policy '{}' (expected 'Never', 'UnconstrainedPosesOnly', or 'Always').",
            policy_name
        )
    );
}

void validate_system_config(const SystemConfig& cfg) {
    if (cfg.runtime.fallback_fps_hz <= 0.0) {
        throw std::runtime_error("runtime.fallback_fps_hz must be > 0.");
    }
    if (utils::siValue(cfg.cone_geometry.small_height) <= 0.0 ||
        utils::siValue(cfg.cone_geometry.small_base_radius) <= 0.0 ||
        utils::siValue(cfg.cone_geometry.big_orange_height) <= 0.0 ||
        utils::siValue(cfg.cone_geometry.big_orange_base_radius) <= 0.0) {
        throw std::runtime_error("physical_constants.cones dimensions must be > 0.");
    }
    if (cfg.yolo_detector.input_size <= 0 || cfg.yolo_detector.num_threads <= 0) {
        throw std::runtime_error("perception.yolo.input_size_px and num_threads must be > 0.");
    }
    if (cfg.track_reconstructor.min_track_width > cfg.track_reconstructor.max_track_width) {
        throw std::runtime_error("planning.track_width.min_track_width_m must be <= max_track_width_m.");
    }
    if (cfg.track_reconstructor.boundary_corridor.min_half_width >
        cfg.track_reconstructor.boundary_corridor.max_half_width) {
        throw std::runtime_error("planning.boundary_corridor.min_half_width_m must be <= max_half_width_m.");
    }
    if (cfg.ui.window_width_px <= 0 || cfg.ui.window_height_px <= 0) {
        throw std::runtime_error("ui.window_width_px and window_height_px must be > 0.");
    }
    if (utils::siValue(cfg.cone_tracker.maneuver_correlation_time) <= 0.0 ||
        utils::siValue(cfg.cone_tracker.yaw_rate_sigma) < 0.0) {
        throw std::runtime_error(
            "tracking.maneuver_correlation_time_s must be > 0 and yaw_rate_sigma_radps >= 0."
        );
    }
    const auto& ex = cfg.global_map.existence;
    if (ex.hit_log_odds <= 0.0 || ex.miss_log_odds <= 0.0) {
        throw std::runtime_error(
            "global_mapping.existence.hit_log_odds and miss_log_odds must be > 0."
        );
    }
    if (ex.min_log_odds >= ex.reject_log_odds ||
        ex.reject_log_odds >= ex.confirm_log_odds ||
        ex.reject_log_odds >= ex.prior_log_odds + ex.hit_log_odds ||
        ex.confirm_log_odds > ex.far_only_max_log_odds ||
        ex.far_only_max_log_odds > ex.max_log_odds ||
        ex.prior_log_odds >= ex.max_log_odds) {
        throw std::runtime_error(
            "global_mapping.existence log-odds bounds are inconsistently ordered."
        );
    }
    if (utils::siValue(ex.max_pruning_closure_rms_residual) <= 0.0 ||
        utils::siValue(ex.unexplained_detection_radius) < 0.0 ||
        ex.unexplained_pose_sigma_scale < 0.0 ||
        utils::siValue(ex.close_corroboration_max_range) <= 0.0 ||
        utils::siValue(ex.close_corroboration_max_range) > utils::siValue(ex.far_only_min_range) ||
        utils::siValue(ex.same_pass_refutation_approach_margin) < 0.0 ||
        utils::siValue(ex.max_approach_curvature) < 0.0 ||
        utils::degValue(ex.max_approach_yaw_difference) <= 0.0 ||
        utils::degValue(ex.max_approach_yaw_difference) >= 90.0 ||
        utils::siValue(ex.tentative_max_visibility_range) <= 0.0 ||
        utils::siValue(ex.confirmed_verification_min_range) < 0.0 ||
        utils::siValue(ex.confirmed_verification_min_range) >
            utils::siValue(ex.confirmed_verification_max_range) ||
        utils::siValue(ex.chassis_footprint_min_x) >
            utils::siValue(ex.chassis_footprint_max_x) ||
        utils::siValue(ex.chassis_footprint_half_width) < 0.0) {
        throw std::runtime_error(
            "global_mapping.existence pruning RMS, corroboration/visibility range, chassis, and approach-heading bounds are invalid."
        );
    }
    const auto& lc = cfg.loop_closure;
    if (lc.closed_loop_base_trans_inlier_scale <= 0.0 ||
        lc.track_lock_anchor_consistency_inlier_scale <= 0.0 ||
        lc.min_track_lock_lon_spread_ratio < 0.0) {
        throw std::runtime_error(
            "loop_closure track-lock inlier and longitudinal spread scales must be valid."
        );
    }
}

} // namespace

SystemConfig load_system_config(const YAML::Node& root, ConfigLoadMode mode) {
    if (!root.IsDefined() || root.IsNull() || !root.IsMap()) {
        throw std::runtime_error("Top-level system configuration must be a YAML mapping.");
    }

    SystemConfig cfg{};
    MapReader top(root, "", mode);

    // 1. Runtime
    top.read_section("runtime", [&](MapReader& r) {
        r.read_scalar("default_video_path", cfg.runtime.default_video_path);
        r.read_scalar("default_camera_config_path", cfg.runtime.default_camera_config_path);
        r.read_scalar("fallback_fps_hz", cfg.runtime.fallback_fps_hz);
    });

    // 2. Physical Constants
    top.read_section("physical_constants", [&](MapReader& r) {
        r.read_section("cones", [&](MapReader& c) {
            c.read_length_m("small_height_m", cfg.cone_geometry.small_height);
            c.read_length_m("small_base_radius_m", cfg.cone_geometry.small_base_radius);
            c.read_length_m("big_orange_height_m", cfg.cone_geometry.big_orange_height);
            c.read_length_m("big_orange_base_radius_m", cfg.cone_geometry.big_orange_base_radius);
        });
    });
    cfg.local_mapper.cone_geometry = cfg.cone_geometry;
    cfg.global_map.cone_geometry = cfg.cone_geometry;
    cfg.ui.cone_geometry = cfg.cone_geometry;

    // 3. Shared Cross-Subsystem Parameters
    top.read_section("shared", [&](MapReader& r) {
        uint64_t reobs_gap = cfg.global_map.reobservation_min_frame_gap;
        uint64_t closed_hold = cfg.global_map.closed_loop_hold_frames;
        uint64_t track_lock = cfg.global_map.recent_track_lock_frames;
        utils::Angle max_heading = cfg.global_map.max_inter_pass_heading_diff;
        r.read_scalar("reobservation_min_frame_gap_frames", reobs_gap);
        r.read_scalar("closed_loop_hold_frames", closed_hold);
        r.read_scalar("recent_track_lock_frames", track_lock);
        r.read_deg_angle("max_inter_pass_heading_diff_deg", max_heading);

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

        r.read_section("color_matching", [&](MapReader& cm) {
            utils::ColorMatchConfig color_cfg{};
            cm.read_scalar("unknown_color_penalty", color_cfg.unknown_color_penalty);
            cm.read_scalar("orange_variant_penalty", color_cfg.orange_variant_penalty);
            cm.read_scalar(
                "low_confidence_color_mismatch_penalty",
                color_cfg.low_confidence_color_mismatch_penalty
            );
            cm.read_scalar("confident_color_threshold", color_cfg.confident_color_threshold);
            cm.read_scalar("min_color_evidence_weight", color_cfg.min_color_evidence_weight);

            cfg.cone_tracker.color_match = color_cfg;
            cfg.global_map.color_match = color_cfg;
        });

        r.read_section("cone_noise_model", [&](MapReader& nm) {
            camera::ConeNoiseModelConfig noise_cfg = cfg.odometry.registration.noise_model;
            nm.read_length_m("longitudinal_sigma_floor_m", noise_cfg.longitudinal_sigma_floor);
            nm.read_length_m("lateral_sigma_floor_m", noise_cfg.lateral_sigma_floor);
            nm.read_scalar(
                "uncorrelated_radial_lateral_weight",
                noise_cfg.uncorrelated_radial_lateral_weight
            );
            nm.read_area_m2("max_observation_variance_m2", noise_cfg.max_observation_variance);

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

        r.read_section("landmark_fusion", [&](MapReader& lf) {
            double info_gain = cfg.global_map.repeated_observation_information_gain;
            utils::Length min_sigma = cfg.global_map.min_landmark_positional_sigma;
            lf.read_scalar("repeated_observation_information_gain", info_gain);
            lf.read_length_m("min_landmark_positional_sigma_m", min_sigma);

            cfg.global_map.repeated_observation_information_gain = info_gain;
            cfg.global_map.min_landmark_positional_sigma = min_sigma;
            cfg.slam_backend.observation.repeated_observation_information_gain = info_gain;
            cfg.slam_backend.observation.min_landmark_positional_sigma = min_sigma;
        });

        r.read_section("fallback_relative_pose", [&](MapReader& fp) {
            utils::Length trans_sigma = cfg.odometry.coasting_trans_sigma_per_frame;
            utils::Angle yaw_sigma = cfg.odometry.coasting_yaw_sigma_per_frame;
            fp.read_length_m("trans_sigma_m", trans_sigma);
            fp.read_deg_angle("yaw_sigma_deg", yaw_sigma);

            cfg.odometry.coasting_trans_sigma_per_frame = trans_sigma;
            cfg.odometry.coasting_yaw_sigma_per_frame = yaw_sigma;
            cfg.slam_backend.backbone.fallback_rel_trans_sigma = trans_sigma;
            cfg.slam_backend.backbone.fallback_rel_yaw_sigma = yaw_sigma;
        });
    });

    // 4. Perception
    top.read_section("perception", [&](MapReader& r) {
        r.read_section("yolo", [&](MapReader& y) {
            auto& yc = cfg.yolo_detector;
            y.read_scalar("model_path", yc.model_path);
            y.read_scalar("input_size_px", yc.input_size);
            y.read_scalar("num_threads", yc.num_threads);
            y.read_scalar("confidence_threshold", yc.confidence_threshold);
            y.read_scalar("nms_iou_threshold", yc.nms_iou_threshold);
            int32_t gray = yc.letterbox_fill_gray;
            y.read_scalar("letterbox_fill_gray", gray);
            yc.letterbox_fill_gray = static_cast<uint8_t>(std::clamp(gray, 0, 255));
            y.read_scalar("input_tensor_name", yc.input_tensor_name);
            y.read_scalar("output_tensor_name", yc.output_tensor_name);
            y.read_scalar("blue_class_id", yc.blue_class_id);
            y.read_scalar("big_orange_class_id", yc.big_orange_class_id);
            y.read_scalar("orange_class_id", yc.orange_class_id);
            y.read_scalar("yellow_class_id", yc.yellow_class_id);
        });

        r.read_section("classic", [&](MapReader& c) {
            auto& cc = cfg.classic_detector;
            c.read_scalar("min_blob_area_px2", cc.min_blob_area);
            c.read_scalar("min_cone_area_px2", cc.min_cone_area);
            c.read_scalar("min_width_px", cc.min_width);
            c.read_scalar("min_height_px", cc.min_height);
            c.read_scalar("min_aspect_ratio", cc.min_aspect_ratio);
            c.read_scalar("max_aspect_ratio", cc.max_aspect_ratio);
            c.read_scalar("min_fill_ratio", cc.min_fill_ratio);
            c.read_scalar("max_fill_ratio", cc.max_fill_ratio);
            c.read_scalar("min_stripe_vertical_overlap_px", cc.min_stripe_vertical_overlap_px);
            c.read_scalar("min_stripe_gap_allowance_px", cc.min_stripe_gap_allowance_px);
            c.read_scalar("stripe_gap_height_scale", cc.stripe_gap_height_scale);
            c.read_scalar("stripe_center_dx_margin_px", cc.stripe_center_dx_margin_px);
            c.read_scalar("stripe_min_width_tolerance_px", cc.stripe_min_width_tolerance_px);
            c.read_scalar("reference_frame_height_px", cc.reference_frame_height_px);
            c.read_scalar("min_expected_height_base_px", cc.min_expected_height_base_px);
            c.read_scalar("min_expected_height_slope_px", cc.min_expected_height_slope_px);
            c.read_scalar("max_expected_height_base_px", cc.max_expected_height_base_px);
            c.read_scalar("max_expected_height_slope_px", cc.max_expected_height_slope_px);
            c.read_scalar("big_orange_height_base_px", cc.big_orange_height_base_px);
            c.read_scalar("big_orange_height_slope_px", cc.big_orange_height_slope_px);
            c.read_scalar("confidence_fill_scale", cc.confidence_fill_scale);
            c.read_scalar("max_confidence", cc.max_confidence);
            c.read_scalar("morph_open_kernel_size_px", cc.morph_open_kernel_size_px);
            c.read_scalar("morph_close_kernel_width_px", cc.morph_close_kernel_width_px);
            c.read_scalar("morph_close_kernel_height_px", cc.morph_close_kernel_height_px);
            c.read_section("hsv_blue", [&](MapReader& b) { read_hsv_range(b, cc.hsv_blue); });
            c.read_section("hsv_yellow", [&](MapReader& b) { read_hsv_range(b, cc.hsv_yellow); });
            c.read_section("hsv_orange_low", [&](MapReader& b) { read_hsv_range(b, cc.hsv_orange_low); });
            c.read_section("hsv_orange_high", [&](MapReader& b) { read_hsv_range(b, cc.hsv_orange_high); });
        });
    });

    // 5. Local Mapping
    top.read_section("local_mapping", [&](MapReader& r) {
        auto& lm = cfg.local_mapper;
        r.read_scalar("min_pixel_sigma_u_px", lm.min_pixel_sigma_u_px);
        r.read_scalar("min_pixel_sigma_v_px", lm.min_pixel_sigma_v_px);
        r.read_scalar("bbox_fraction_sigma", lm.bbox_fraction_sigma);
        r.read_scalar("min_confidence_for_scaling", lm.min_confidence_for_scaling);
        r.read_area_m2("covariance_regularization_m2", lm.covariance_regularization);
        r.read_deg_angle("dynamic_pitch_sigma_deg", lm.dynamic_pitch_sigma);
        r.read_deg_angle("dynamic_roll_sigma_deg", lm.dynamic_roll_sigma);
        r.read_length_m("max_range_m", lm.max_range);
        r.read_scalar("horizon_ray_z_cutoff", lm.horizon_ray_z_cutoff);
    });

    // 6. Tracking
    top.read_section("tracking", [&](MapReader& r) {
        auto& t = cfg.cone_tracker;
        r.read_scalar("mahalanobis_gate_sigma", t.association.mahalanobis_gate);
        r.read_length_m("max_association_distance_m", t.max_association_distance);
        r.read_scalar(
            "ambiguous_mahalanobis_margin_sigma",
            t.association.ambiguous_mahalanobis_margin
        );
        r.read_length_m(
            "min_ambiguous_observation_separation_m",
            t.association.min_ambiguous_col_separation
        );
        r.read_scalar("tentative_state_cost_bias", t.tentative_state_cost_bias);
        r.read_scalar("lost_state_cost_bias", t.lost_state_cost_bias);
        r.read_scalar("min_hits_to_confirm", t.min_hits_to_confirm);
        r.read_scalar("min_hits_for_initial_velocity", t.min_hits_for_initial_velocity);
        r.read_scalar("max_tentative_misses_frames", t.max_tentative_misses);
        r.read_scalar("misses_to_lost_frames", t.misses_to_lost);
        r.read_scalar("max_lost_misses_frames", t.max_lost_misses);
        r.read_scalar("max_out_of_fov_misses_frames", t.max_out_of_fov_misses);
        r.read_speed_mps("default_ego_forward_speed_mps", t.default_ego_forward_speed);
        r.read_speed_mps("initial_velocity_sigma_mps", t.initial_velocity_sigma);
        r.read_accel_mps2("longitudinal_accel_sigma_mps2", t.longitudinal_accel_sigma);
        r.read_accel_mps2("lateral_accel_sigma_mps2", t.lateral_accel_sigma);
        r.read_ang_accel_radps2("yaw_accel_sigma_radps2", t.yaw_accel_sigma);
        r.read_ang_speed_radps("yaw_rate_sigma_radps", t.yaw_rate_sigma);
        r.read_duration_s("maneuver_correlation_time_s", t.maneuver_correlation_time);
        r.read_area_m2("position_process_variance_floor_m2", t.position_process_variance_floor);
        r.read_scalar("coasting_velocity_damping", t.coasting_velocity_damping);
        r.read_duration_s("min_prediction_dt_s", t.min_prediction_dt);
        r.read_duration_s("max_prediction_dt_s", t.max_prediction_dt);
        r.read_length_m("fov_min_x_margin_m", t.fov_min_x_margin);
        r.read_deg_angle("fov_half_angle_margin_deg", t.fov_half_angle_margin);
    });

    // 7. Odometry & Registration
    top.read_section("odometry", [&](MapReader& r) {
        r.read_section("filter", [&](MapReader& f) {
            auto& o = cfg.odometry;
            auto& v = o.velocity;
            f.read_scalar("max_degraded_frames", o.max_degraded_frames);
            f.read_scalar("coasting_velocity_damping", v.coasting_velocity_damping);
            f.read_duration_s("yaw_rate_smoothing_tau_s", v.yaw_rate_smoothing_tau);
            f.read_scalar("weak_geometry_smoothing_factor", v.weak_geometry_smoothing_factor);
            f.read_scalar("speed_filter_alpha", v.speed_filter_alpha);
            f.read_scalar("speed_filter_beta", v.speed_filter_beta);
            f.read_scalar("accel_damping", v.accel_damping);
            f.read_accel_mps2("max_longitudinal_accel_mps2", v.max_longitudinal_accel);
            f.read_speed_mps("speed_innovation_huber_mps", v.speed_innovation_huber);
            f.read_duration_s("min_step_dt_s", o.min_step_dt);
            f.read_duration_s("max_step_dt_s", o.max_step_dt);
            f.read_length_m("standstill_deadband_m", v.standstill_deadband);
            f.read_scalar("nominal_frame_rate_hz", v.nominal_frame_rate_hz);
        });

        r.read_section("registration", [&](MapReader& reg) {
            auto& rc = cfg.odometry.registration;
            reg.read_scalar("min_inliers", rc.consensus.min_inliers);
            reg.read_scalar(
                "min_well_constrained_inliers",
                rc.consensus.min_well_constrained_inliers
            );
            reg.read_scalar("max_consensus_candidates", rc.consensus.max_consensus_candidates);
            reg.read_scalar("min_track_consecutive_hits", rc.filter.min_track_consecutive_hits);
            reg.read_length_m("max_registration_range_m", rc.filter.max_registration_range);
            reg.read_length_m("min_pair_baseline_m", rc.consensus.min_pair_baseline);
            reg.read_length_m(
                "max_pair_distance_mismatch_m",
                rc.consensus.max_pair_distance_mismatch
            );
            reg.read_length_m("min_spatial_spread_m", rc.observability.min_spatial_spread);
            reg.read_length_m(
                "nonholonomic_lateral_sigma_m",
                rc.solver.nonholonomic_lateral_sigma
            );
            reg.read_length_m("longitudinal_depth_scale_m", rc.pitch.longitudinal_depth_scale);
            reg.read_curvature_inv_m("pitch_coupling_sigma_inv_m", rc.pitch.pitch_coupling_sigma);
            reg.read_length_m(
                "min_pitch_decoupling_depth_span_m",
                rc.pitch.min_pitch_decoupling_depth_span
            );
            reg.read_length_m(
                "pitch_decoupling_huber_threshold_m",
                rc.pitch.pitch_decoupling_huber_threshold
            );
            reg.read_length_m("pitch_decoupling_min_depth_m", rc.pitch.pitch_decoupling_min_depth);
            reg.read_scalar(
                "pitch_decoupling_depth_noise_scale",
                rc.pitch.pitch_decoupling_depth_noise_scale
            );
            reg.read_scalar(
                "pitch_decoupling_min_correspondences",
                rc.pitch.pitch_decoupling_min_correspondences
            );
            reg.read_scalar(
                "pitch_decoupling_irls_iterations",
                rc.pitch.pitch_decoupling_irls_iterations
            );
            reg.read_scalar("pitch_polish_dx_anchor_info", rc.pitch.pitch_polish_dx_anchor_info);
            reg.read_scalar(
                "consensus_mahalanobis_gate_sigma",
                rc.consensus.consensus_mahalanobis_gate
            );
            reg.read_scalar("inlier_mahalanobis_gate_sigma", rc.consensus.inlier_mahalanobis_gate);
            reg.read_scalar("huber_threshold_sigma", rc.solver.huber_threshold);
            reg.read_scalar("min_inlier_ratio", rc.consensus.min_inlier_ratio);
            reg.read_scalar(
                "min_candidates_for_inlier_ratio_check",
                rc.consensus.min_candidates_for_inlier_ratio_check
            );
            reg.read_scalar("max_iterations", rc.solver.max_iterations);
            reg.read_scalar("convergence_step_tol", rc.solver.convergence_step_tol);
            reg.read_scalar("lm_initial_damping", rc.solver.lm_initial_damping);
            reg.read_scalar("lm_min_damping", rc.solver.lm_min_damping);
            reg.read_scalar("lm_max_damping", rc.solver.lm_max_damping);
            reg.read_scalar("lm_damping_decrease_factor", rc.solver.lm_damping_decrease_factor);
            reg.read_scalar("lm_damping_increase_factor", rc.solver.lm_damping_increase_factor);
            reg.read_scalar("max_condition_number", rc.observability.max_condition_number);
            reg.read_scalar("weak_condition_number", rc.observability.weak_condition_number);
            reg.read_speed_mps("max_plausible_speed_mps", rc.observability.max_plausible_speed);
            reg.read_ang_speed_radps(
                "max_plausible_yaw_rate_radps",
                rc.observability.max_plausible_yaw_rate
            );
            reg.read_scalar(
                "shared_trans_fraction_sigma",
                rc.observability.shared_trans_fraction_sigma
            );
            reg.read_scalar(
                "shared_lateral_step_fraction",
                rc.observability.shared_lateral_step_fraction
            );
            reg.read_length_m(
                "shared_trans_floor_sigma_m",
                rc.observability.shared_trans_floor_sigma
            );
            reg.read_deg_angle(
                "shared_yaw_floor_sigma_deg",
                rc.observability.shared_yaw_floor_sigma
            );
            reg.read_scalar("tentative_track_weight", rc.filter.tentative_track_weight);
        });
    });

    // 8. Global Mapping
    top.read_section("global_mapping", [&](MapReader& r) {
        auto& gm = cfg.global_map;
        r.read_scalar("mahalanobis_gate_sigma", gm.mahalanobis_gate);
        r.read_scalar("continuity_mahalanobis_gate_sigma", gm.continuity_mahalanobis_gate);
        r.read_length_m("max_association_distance_m", gm.max_association_distance);
        r.read_length_m(
            "max_continuity_association_distance_m",
            gm.max_continuity_association_distance
        );
        r.read_scalar("ambiguous_mahalanobis_margin_sigma", gm.ambiguous_mahalanobis_margin);
        r.read_length_m("min_ambiguous_separation_m", gm.min_ambiguous_separation);
        r.read_length_m("min_distinct_cone_separation_m", gm.min_distinct_cone_separation);
        r.read_scalar("track_continuity_cost_bonus", gm.track_continuity_cost_bonus);
        r.read_scalar("huber_mahalanobis_threshold_sigma", gm.huber_mahalanobis_threshold);
        r.read_scalar("tentative_landmark_cost_bias", gm.tentative_landmark_cost_bias);
        r.read_scalar("min_track_hits_to_initialize", gm.min_track_hits_to_initialize);
        r.read_scalar("min_observations_to_confirm", gm.min_observations_to_confirm);
        r.read_area_m2("max_confirmation_variance_m2", gm.max_confirmation_variance);
        r.read_length_m("max_initialization_range_m", gm.max_initialization_range);
        r.read_area_m2("max_initialization_variance_m2", gm.max_initialization_variance);
        r.read_section("existence", [&](MapReader& ex_r) {
            auto& ex = gm.existence;
            ex_r.read_scalar("prior_log_odds", ex.prior_log_odds);
            ex_r.read_scalar("hit_log_odds", ex.hit_log_odds);
            ex_r.read_scalar("miss_log_odds", ex.miss_log_odds);
            ex_r.read_scalar("max_log_odds", ex.max_log_odds);
            ex_r.read_scalar("min_log_odds", ex.min_log_odds);
            ex_r.read_scalar("far_only_max_log_odds", ex.far_only_max_log_odds);
            ex_r.read_scalar("confirm_log_odds", ex.confirm_log_odds);
            ex_r.read_scalar("reject_log_odds", ex.reject_log_odds);
            ex_r.read_scalar(
                "max_tentative_consecutive_misses_frames",
                ex.max_tentative_consecutive_misses
            );
            ex_r.read_scalar("max_tentative_unseen_frames", ex.max_tentative_unseen_frames);
            ex_r.read_length_m(
                "close_corroboration_max_range_m",
                ex.close_corroboration_max_range
            );
            ex_r.read_scalar(
                "min_close_observations_to_certify_pass",
                ex.min_close_observations_to_certify_pass
            );
            ex_r.read_scalar(
                "min_observations_to_certify_pass",
                ex.min_observations_to_certify_pass
            );
            ex_r.read_length_m(
                "same_pass_refutation_approach_margin_m",
                ex.same_pass_refutation_approach_margin
            );
            ex_r.read_curvature_inv_m(
                "max_approach_curvature_inv_m",
                ex.max_approach_curvature
            );
            ex_r.read_deg_angle(
                "max_approach_yaw_difference_deg",
                ex.max_approach_yaw_difference
            );
            ex_r.read_scalar(
                "min_inter_pass_matches_for_pruning",
                ex.min_inter_pass_matches_for_pruning
            );
            ex_r.read_length_m(
                "max_pruning_closure_rms_residual_m",
                ex.max_pruning_closure_rms_residual
            );
            ex_r.read_length_m(
                "unexplained_detection_radius_m",
                ex.unexplained_detection_radius
            );
            ex_r.read_scalar(
                "unexplained_pose_sigma_scale",
                ex.unexplained_pose_sigma_scale
            );
            ex_r.read_length_m("min_visibility_x_m", ex.min_visibility_x);
            ex_r.read_length_m(
                "tentative_max_visibility_range_m",
                ex.tentative_max_visibility_range
            );
            ex_r.read_length_m(
                "confirmed_verification_min_range_m",
                ex.confirmed_verification_min_range
            );
            ex_r.read_length_m(
                "confirmed_verification_max_range_m",
                ex.confirmed_verification_max_range
            );
            ex_r.read_deg_angle("visibility_fov_margin_deg", ex.visibility_fov_margin);
            ex_r.read_scalar("roi_border_margin_px", ex.roi_border_margin_px);
            ex_r.read_length_m("occlusion_min_depth_gap_m", ex.occlusion_min_depth_gap);
            ex_r.read_scalar(
                "occlusion_width_padding_ratio",
                ex.occlusion_width_padding_ratio
            );
            ex_r.read_scalar(
                "occlusion_height_padding_ratio",
                ex.occlusion_height_padding_ratio
            );
            ex_r.read_scalar("occlusion_min_padding_px", ex.occlusion_min_padding_px);
            ex_r.read_length_m("chassis_footprint_min_x_m", ex.chassis_footprint_min_x);
            ex_r.read_length_m("chassis_footprint_max_x_m", ex.chassis_footprint_max_x);
            ex_r.read_length_m(
                "chassis_footprint_half_width_m",
                ex.chassis_footprint_half_width
            );
            ex_r.read_length_m("far_only_min_range_m", ex.far_only_min_range);
            ex_r.read_scalar(
                "far_only_well_supported_min_obs",
                ex.far_only_well_supported_min_obs
            );
            ex_r.read_length_m(
                "far_only_wide_pass_lat_limit_m",
                ex.far_only_wide_pass_lat_limit
            );
            ex_r.read_length_m(
                "far_only_tight_pass_lat_limit_m",
                ex.far_only_tight_pass_lat_limit
            );
            ex_r.read_length_m("far_only_pass_x_threshold_m", ex.far_only_pass_x_threshold);
        });
        r.read_scalar("cross_ray_variance_fraction", gm.cross_ray_variance_fraction);
        r.read_length_m("cone_base_sigma_floor_m", gm.cone_base_sigma_floor);
        r.read_length_m("max_local_pose_trans_sigma_m", gm.max_local_pose_trans_sigma);
        r.read_deg_angle("max_local_pose_yaw_sigma_deg", gm.max_local_pose_yaw_sigma);
        r.read_length_m("drift_sigma_per_missed_frame_m", gm.drift_sigma_per_missed_frame);
        r.read_scalar("max_drift_missed_frames", gm.max_drift_missed_frames);
        r.read_area_m2(
            "max_reobservation_fusion_variance_m2",
            gm.max_reobservation_fusion_variance
        );
        r.read_scalar(
            "reobservation_continuity_mahalanobis_gate_sigma",
            gm.reobservation_continuity_mahalanobis_gate
        );
        r.read_deg_angle("max_reobservation_yaw_difference_deg", gm.max_reobservation_yaw_difference);
        r.read_length_m(
            "max_reobservation_association_range_m",
            gm.max_reobservation_association_range
        );
        r.read_length_m("corridor_max_initialization_range_m", gm.corridor_max_initialization_range);
        r.read_length_m("corridor_min_distinct_separation_m", gm.corridor_min_distinct_separation);
        r.read_length_m("inter_pass_handoff_max_distance_m", gm.inter_pass_handoff_max_distance);
        r.read_scalar("post_lap_new_landmark_min_matches", gm.post_lap_new_landmark_min_matches);
        r.read_length_m("duplicate_merge_max_distance_m", gm.duplicate_merge_max_distance);
        r.read_scalar(
            "duplicate_merge_mahalanobis_gate_sigma",
            gm.duplicate_merge_mahalanobis_gate
        );
        r.read_scalar("dedup_max_frame_overlap_ratio", gm.dedup_max_frame_overlap_ratio);
        r.read_scalar(
            "dedup_overlapping_mahalanobis_gate_sigma",
            gm.dedup_overlapping_mahalanobis_gate
        );
    });

    // 9. Loop Closure
    top.read_section("loop_closure", [&](MapReader& r) {
        auto& lc = cfg.loop_closure;
        r.read_scalar("min_query_track_hits", lc.min_query_track_hits);
        r.read_length_m("max_query_cone_range_m", lc.max_query_cone_range);
        r.read_scalar("max_query_cone_variance_m2", lc.max_query_cone_variance_m2);
        r.read_length_m("candidate_search_radius_m", lc.candidate_search_radius);
        r.read_scalar("min_constellation_landmarks", lc.min_constellation_landmarks);
        r.read_scalar("min_sparse_map_landmarks", lc.min_sparse_map_landmarks);
        cfg.global_map.min_sparse_map_landmarks = lc.min_sparse_map_landmarks;
        r.read_scalar("corridor_min_historical_landmarks", lc.corridor_min_historical_landmarks);
        r.read_length_m("min_pair_baseline_m", lc.min_pair_baseline);
        r.read_length_m("max_pair_distance_mismatch_m", lc.max_pair_distance_mismatch);
        r.read_length_m("max_pose_translation_correction_m", lc.max_pose_translation_correction);
        r.read_deg_angle("max_pose_yaw_correction_deg", lc.max_pose_yaw_correction);
        r.read_length_m(
            "max_track_lock_translation_correction_m",
            lc.max_track_lock_translation_correction
        );
        r.read_length_m("hypothesis_cluster_radius_m", lc.hypothesis_cluster_radius);
        r.read_deg_angle("hypothesis_cluster_yaw_deg", lc.hypothesis_cluster_yaw);
        r.read_scalar("max_published_candidates", lc.max_published_candidates);
        r.read_scalar("open_loop_trans_drift_per_m", lc.open_loop_trans_drift_per_m);
        r.read_scalar("open_loop_yaw_drift_deg_per_m", lc.open_loop_yaw_drift_deg_per_m);
        r.read_scalar("max_drift_search_radius_fraction", lc.max_drift_search_radius_fraction);
        r.read_scalar(
            "closed_loop_base_trans_inlier_scale",
            lc.closed_loop_base_trans_inlier_scale
        );
        r.read_scalar(
            "track_lock_anchor_consistency_inlier_scale",
            lc.track_lock_anchor_consistency_inlier_scale
        );
        r.read_scalar("global_reloc_min_inliers", lc.global_reloc_min_inliers);
        r.read_length_m("global_reloc_max_rms_residual_m", lc.global_reloc_max_rms_residual);
        r.read_length_m(
            "global_reloc_max_pair_distance_mismatch_m",
            lc.global_reloc_max_pair_distance_mismatch
        );
        r.read_scalar(
            "global_reloc_ambiguous_cost_ratio_margin",
            lc.global_reloc_ambiguous_cost_ratio_margin
        );
        r.read_scalar("global_reloc_max_query_cones", lc.global_reloc_max_query_cones);
        r.read_scalar("global_reloc_max_clusters", lc.global_reloc_max_clusters);
        r.read_scalar("global_max_pre_score_clusters", lc.global_max_pre_score_clusters);
        r.read_length_m("global_nominal_lookup_range_m", lc.global_nominal_lookup_range);
        r.read_length_m("global_local_range_margin_m", lc.global_local_range_margin);
        r.read_scalar("global_reloc_min_consistent_frames", lc.global_reloc_min_consistent_frames);
        r.read_length_m(
            "global_reloc_min_confirmation_travel_m",
            lc.global_reloc_min_confirmation_travel
        );
        r.read_scalar("global_reloc_min_unique_landmarks", lc.global_reloc_min_unique_landmarks);
        r.read_scalar(
            "global_reloc_max_consecutive_misses_frames",
            lc.global_reloc_max_consecutive_misses
        );
        r.read_scalar(
            "global_reloc_temporal_max_frame_gap_frames",
            lc.global_reloc_temporal_max_frame_gap
        );
        r.read_length_m("global_reloc_temporal_trans_tol_m", lc.global_reloc_temporal_trans_tol);
        r.read_deg_angle("global_reloc_temporal_yaw_tol_deg", lc.global_reloc_temporal_yaw_tol);
        r.read_length_m(
            "global_reloc_local_refine_trans_limit_m",
            lc.global_reloc_local_refine_trans_limit
        );
        r.read_deg_angle(
            "global_reloc_local_refine_yaw_limit_deg",
            lc.global_reloc_local_refine_yaw_limit
        );
        r.read_length_m("verification_inlier_radius_m", lc.verification_inlier_radius);
        r.read_scalar("verification_mahalanobis_gate_sigma", lc.verification_mahalanobis_gate);
        r.read_deg_angle("max_verification_heading_diff_deg", lc.max_verification_heading_diff);
        r.read_scalar("min_verified_inliers", lc.min_verified_inliers);
        r.read_scalar("min_inlier_numerator", lc.min_inlier_numerator);
        r.read_scalar("min_inlier_denominator", lc.min_inlier_denominator);
        r.read_length_m("min_constellation_spread_m", lc.min_constellation_spread);
        r.read_length_m("min_lateral_span_m", lc.min_lateral_span);
        r.read_length_m("max_verified_rms_residual_m", lc.max_verified_rms_residual);
        r.read_length_m("distinct_hypothesis_separation_m", lc.distinct_hypothesis_separation);
        r.read_scalar("ambiguous_cost_ratio_margin", lc.ambiguous_cost_ratio_margin);
        r.read_scalar("min_competing_candidate_cost", lc.min_competing_candidate_cost);
        r.read_scalar(
            "competing_candidate_min_overlap_ratio",
            lc.competing_candidate_min_overlap_ratio
        );
        r.read_scalar("competing_candidate_inlier_margin", lc.competing_candidate_inlier_margin);
        r.read_scalar("min_competing_candidate_inliers", lc.min_competing_candidate_inliers);
        r.read_scalar("unknown_color_evidence_penalty", lc.unknown_color_evidence_penalty);
        r.read_scalar(
            "uninformative_color_mismatch_penalty",
            lc.uninformative_color_mismatch_penalty
        );
        r.read_scalar("max_color_cosine_penalty", lc.max_color_cosine_penalty);
        r.read_scalar(
            "correspondence_cov_diagonal_floor_m2",
            lc.correspondence_cov_diagonal_floor_m2
        );
        r.read_scalar("correspondence_mahalanobis_weight", lc.correspondence_mahalanobis_weight);
        r.read_scalar(
            "correspondence_max_color_cost_allowance",
            lc.correspondence_max_color_cost_allowance
        );
        r.read_scalar("kabsch_min_point_variance_m2", lc.kabsch_min_point_variance_m2);
        r.read_scalar("min_track_lock_kabsch_spread_m2", lc.min_track_lock_kabsch_spread_m2);
        r.read_scalar(
            "min_track_lock_full_bearing_cones",
            lc.min_track_lock_full_bearing_cones
        );
        r.read_scalar(
            "min_track_lock_lon_spread_ratio",
            lc.min_track_lock_lon_spread_ratio
        );
        r.read_scalar("start_zone_max_frame", lc.start_zone_max_frame);
        r.read_length_m("start_zone_landmark_radius_m", lc.start_zone_landmark_radius);
        r.read_length_m("min_lap_arc_length_m", lc.min_lap_arc_length);
        r.read_length_m("min_lap_excursion_distance_m", lc.min_lap_excursion_distance);
        r.read_scalar("min_lap_frames", lc.min_lap_frames);
        r.read_length_m("start_finish_gate_radius_m", lc.start_finish_gate_radius);
        r.read_deg_angle("max_start_heading_diff_deg", lc.max_start_heading_diff);
        r.read_scalar("min_lap_completion_landmarks", lc.min_lap_completion_landmarks);
        r.read_length_m("max_valid_odometry_step_m", lc.max_valid_odometry_step);
        r.read_scalar("start_departure_min_arc_fraction", lc.start_departure_min_arc_fraction);
        r.read_length_m("reloc_jump_arc_skip_threshold_m", lc.reloc_jump_arc_skip_threshold);
    });

    // 10. SLAM Backend & Optimizer
    top.read_section("slam_backend", [&](MapReader& r) {
        auto& sb = cfg.slam_backend;
        r.read_section("optimizer", [&](MapReader& o) {
            auto& oc = sb.optimizer;
            std::string method_str = "LevenbergMarquardt";
            o.read_scalar("method", method_str);
            oc.method = parse_solver_method(method_str);
            o.read_scalar("max_iterations", oc.max_iterations);
            o.read_scalar("max_lm_trials", oc.max_lm_trials);
            o.read_scalar("gradient_inf_tol", oc.gradient_inf_tol);
            o.read_scalar("step_norm_tol", oc.step_norm_tol);
            o.read_scalar("relative_cost_tol", oc.relative_cost_tol);
            o.read_scalar("initial_lambda", oc.initial_lambda);
            o.read_scalar("min_lambda", oc.min_lambda);
            o.read_scalar("max_lambda", oc.max_lambda);
            o.read_scalar("diagonal_damping_floor", oc.diagonal_damping_floor);
            o.read_scalar("gauss_newton_reg_floor", oc.gauss_newton_reg_floor);
            o.read_scalar("lm_initial_nu", oc.lm_initial_nu);
            o.read_scalar("lm_nu_growth_factor", oc.lm_nu_growth_factor);
            o.read_scalar("lm_min_shrink_factor", oc.lm_min_shrink_factor);
            o.read_scalar("lm_inflated_lambda_factor", oc.lm_inflated_lambda_factor);
        });

        if (r.has_key("backbone_mode")) {
            std::string backbone_mode_str;
            r.read_scalar("backbone_mode", backbone_mode_str);
            sb.backbone.mode = parse_backbone_mode(backbone_mode_str);
        } else {
            std::string policy_str = "UnconstrainedPosesOnly";
            r.read_scalar("relative_pose_policy", policy_str);
            bool use_diff_backbone = true;
            r.read_scalar("use_differential_backbone", use_diff_backbone);
            sb.backbone.mode = parse_legacy_backbone_mode(policy_str, use_diff_backbone);
        }

        r.read_scalar("optimize_every_n_frames", sb.cadence.optimize_every_n_frames);
        r.read_scalar("closure_reopt_cooldown_frames", sb.cadence.closure_reopt_cooldown_frames);
        r.read_scalar("loop_closure_max_iterations", sb.cadence.loop_closure_max_iterations);
        r.read_scalar("max_full_rate_pose_window", sb.windowing.max_full_rate_pose_window);
        r.read_scalar("open_loop_sliding_pose_window", sb.windowing.open_loop_sliding_pose_window);
        r.read_scalar("min_open_loop_window_floor", sb.windowing.min_open_loop_window_floor);
        r.read_scalar(
            "closed_loop_sliding_pose_window",
            sb.windowing.closed_loop_sliding_pose_window
        );
        r.read_scalar("historical_keyframe_stride", sb.windowing.historical_keyframe_stride);
        r.read_scalar("max_historical_keyframes", sb.windowing.max_historical_keyframes);
        r.read_scalar(
            "max_historical_obs_per_landmark",
            sb.windowing.max_historical_obs_per_landmark
        );
        r.read_scalar(
            "min_active_pass1_obs_per_landmark",
            sb.windowing.min_active_pass1_obs_per_landmark
        );
        r.read_scalar("anchored_gauge_min_landmarks", sb.windowing.anchored_gauge_min_landmarks);
        r.read_length_m(
            "anchored_landmark_prior_sigma_m",
            sb.windowing.anchored_landmark_prior_sigma
        );
        r.read_length_m("anchored_reobs_sigma_floor_m", sb.windowing.anchored_reobs_sigma_floor);
        r.read_angular_var_rad2(
            "closed_loop_max_yaw_var_rad2",
            sb.windowing.closed_loop_max_yaw_var
        );
        r.read_length_m(
            "closed_loop_window_prior_trans_sigma_m",
            sb.windowing.closed_loop_window_prior_trans_sigma
        );
        r.read_deg_angle(
            "closed_loop_window_prior_yaw_sigma_deg",
            sb.windowing.closed_loop_window_prior_yaw_sigma
        );
        r.read_length_m(
            "relocalization_reset_trans_threshold_m",
            sb.relocalization.reset_trans_threshold
        );
        r.read_deg_angle(
            "relocalization_reset_yaw_threshold_deg",
            sb.relocalization.reset_yaw_threshold
        );
        r.read_scalar("relocalization_anchor_min_matches", sb.relocalization.anchor_min_matches);
        r.read_speed_mps("max_kinematic_sync_dv_mps", sb.kinematic_sync.max_dv);
        r.read_ang_speed_radps("max_kinematic_sync_dw_radps", sb.kinematic_sync.max_dw);
        r.read_scalar("kinematic_sync_window_frames", sb.kinematic_sync.window_frames);
        r.read_speed_mps("kinematic_sync_huber_dv_mps", sb.kinematic_sync.huber_dv);
        r.read_ang_speed_radps("kinematic_sync_huber_dw_radps", sb.kinematic_sync.huber_dw);
        r.read_duration_s("kinematic_sync_min_dt_s", sb.kinematic_sync.min_dt);
        r.read_duration_s("kinematic_sync_max_dt_s", sb.kinematic_sync.max_dt);
        r.read_scalar(
            "min_shared_multiview_landmarks",
            sb.backbone.min_shared_multiview_landmarks
        );
        r.read_length_m(
            "min_multiview_spatial_spread_m",
            sb.backbone.min_multiview_spatial_spread
        );
        r.read_scalar("huber_cone_threshold_sigma", sb.observation.huber_cone_threshold);
        r.read_scalar(
            "multipass_huber_threshold_sigma",
            sb.observation.multipass_huber_threshold
        );
        r.read_scalar(
            "huber_relative_pose_threshold_sigma",
            sb.backbone.huber_relative_pose_threshold
        );
        r.read_scalar(
            "min_inter_pass_yaw_gate_frames",
            sb.observation.min_inter_pass_yaw_gate_frames
        );
        r.read_length_m("excess_range_margin_m", sb.observation.excess_range_margin);
        r.read_scalar(
            "excess_range_weight_quad_scale_inv_m2",
            sb.observation.excess_range_weight_quad_scale
        );
        r.read_scalar(
            "single_pass_depth_discount_weight",
            sb.observation.single_pass_depth_discount_weight
        );
        r.read_scalar(
            "multi_pass_depth_discount_weight",
            sb.observation.multi_pass_depth_discount_weight
        );
        r.read_area_m2(
            "differential_backbone_min_trans_var_m2",
            sb.backbone.differential_min_trans_var
        );
        r.read_angular_var_rad2(
            "differential_backbone_min_yaw_var_rad2",
            sb.backbone.differential_min_yaw_var
        );
        r.read_angular_var_rad2(
            "differential_backbone_max_yaw_var_rad2",
            sb.backbone.differential_max_yaw_var
        );
        r.read_length_m("anchor_prior_trans_sigma_m", sb.windowing.anchor_prior_trans_sigma);
        r.read_rad_angle("anchor_prior_yaw_sigma_rad", sb.windowing.anchor_prior_yaw_sigma);
        r.read_length_m("planar_arc_lateral_sigma_m", sb.backbone.planar_arc_lateral_sigma);
        r.read_length_m("constant_velocity_lon_sigma_m", sb.backbone.constant_velocity_lon_sigma);
        r.read_deg_angle(
            "constant_velocity_yaw_sigma_deg",
            sb.backbone.constant_velocity_yaw_sigma
        );
        r.read_scalar("depth_correlation_rho", sb.observation.depth_correlation_rho);
        r.read_scalar("max_correlated_depth_frames", sb.observation.max_correlated_depth_frames);
        r.read_scalar("marginal_diagonal_reg", sb.marginal_diagonal_reg);
    });

    // 11. Track Reconstruction & Planning
    top.read_section("planning", [&](MapReader& r) {
        auto& p = cfg.track_reconstructor;
        r.read_scalar("color_dirichlet_prior", p.color_dirichlet_prior);
        r.read_scalar("default_color_confidence", p.default_color_confidence);
        r.read_length_m("trajectory_lateral_scale_m", p.trajectory_lateral_scale);
        r.read_length_m("max_trajectory_association_dist_m", p.max_trajectory_association_dist);
        r.read_scalar("color_logit_weight", p.color_logit_weight);
        r.read_scalar("position_logit_weight", p.position_logit_weight);
        r.read_scalar("neighborhood_logit_weight", p.neighborhood_logit_weight);
        r.read_scalar(
            "confident_side_probability_threshold",
            p.confident_side_probability_threshold
        );
        r.read_length_m("max_reliable_longitudinal_range_m", p.max_reliable_longitudinal_range);
        r.read_scalar("pass1_entry_window_frames", p.pass1_entry_window_frames);

        r.read_section("track_width", [&](MapReader& tw) {
            tw.read_length_m("min_track_width_m", p.min_track_width);
            tw.read_length_m("nominal_track_width_m", p.nominal_track_width);
            tw.read_length_m("max_track_width_m", p.max_track_width);
            tw.read_length_m("track_width_sigma_m", p.track_width_sigma);
            tw.read_scalar("max_cross_leg_frame_gap_frames", p.max_cross_leg_frame_gap);
            tw.read_scalar(
                "max_segment_projection_frame_gap_frames",
                p.max_segment_projection_frame_gap
            );
        });

        r.read_length_m("min_gate_step_length_m", p.min_gate_step_length);
        r.read_length_m("nominal_gate_step_length_m", p.nominal_gate_step_length);
        r.read_length_m("max_gate_step_length_m", p.max_gate_step_length);
        r.read_length_m("max_corridor_gate_distance_m", p.max_corridor_gate_distance);
        r.read_deg_angle("max_step_heading_change_deg", p.max_step_heading_change);
        r.read_deg_angle("max_gate_normal_misalignment_deg", p.max_gate_normal_misalignment);
        r.read_scalar("beam_width", p.beam_width);
        r.read_scalar("max_candidate_paths", p.max_candidate_paths);
        r.read_scalar("geometry_score_weight", p.geometry_score_weight);
        r.read_scalar("continuity_score_weight", p.continuity_score_weight);
        r.read_scalar("track_width_score_weight", p.track_width_score_weight);
        r.read_scalar("color_score_weight", p.color_score_weight);
        r.read_scalar("min_closed_loop_gates", p.min_closed_loop_gates);
        r.read_length_m("min_closed_loop_arc_length_m", p.min_closed_loop_arc_length);
        r.read_length_m("min_closed_loop_excursion_m", p.min_closed_loop_excursion);
        r.read_length_m("max_loop_closure_gate_gap_m", p.max_loop_closure_gate_gap);
        r.read_deg_angle("max_loop_closure_heading_diff_deg", p.max_loop_closure_heading_diff);
        r.read_length_m("min_knot_spacing_m", p.min_knot_spacing);
        r.read_scalar("midpoint_smoothing_alpha", p.midpoint_smoothing_alpha);
        r.read_scalar("midpoint_smoothing_passes", p.midpoint_smoothing_passes);
        r.read_length_m("spline_sample_step_m", p.spline_sample_step);

        r.read_section("local_cone_extension", [&](MapReader& le) {
            le.read_scalar("enable", p.enable_local_cone_extension);
            le.read_length_m("max_range_m", p.max_local_extension_range);
            le.read_length_m("min_x_m", p.min_local_extension_x);
            le.read_length_m("dedup_radius_m", p.local_cone_dedup_radius);
            le.read_scalar("min_hits", p.min_local_hits_for_extension);
        });

        r.read_section("classifier", [&](MapReader& cl) {
            auto& c = p.classifier;
            cl.read_length_m("abeam_max_x_m", c.abeam_max_x);
            cl.read_scalar("abeam_longitudinal_weight", c.abeam_longitudinal_weight);
            cl.read_scalar("abeam_lateral_weight", c.abeam_lateral_weight);
            cl.read_length_m("pre_abeam_min_x_m", c.pre_abeam_min_x);
            cl.read_scalar("pre_abeam_distance_decay", c.pre_abeam_distance_decay);
            cl.read_scalar("pre_abeam_position_weight_scale", c.pre_abeam_position_weight_scale);
            cl.read_length_m("neighborhood_min_dist_m", c.neighborhood_min_dist);
            cl.read_scalar("neighborhood_prior_color_weight", c.neighborhood_prior_color_weight);
            cl.read_scalar("neighborhood_prior_pos_weight", c.neighborhood_prior_pos_weight);
            cl.read_length_m("neighborhood_interior_max_dist_m", c.neighborhood_interior_max_dist);
            cl.read_length_m("neighborhood_endpoint_min_step_m", c.neighborhood_endpoint_min_step);
            cl.read_length_m("neighborhood_endpoint_max_dist_m", c.neighborhood_endpoint_max_dist);
            cl.read_scalar("neighborhood_min_collinear_cos", c.neighborhood_min_collinear_cos);
            cl.read_length_m(
                "neighborhood_opposite_min_width_m",
                c.neighborhood_opposite_min_width
            );
            cl.read_length_m(
                "neighborhood_opposite_max_width_m",
                c.neighborhood_opposite_max_width
            );
            cl.read_scalar("neighborhood_max_along_fraction", c.neighborhood_max_along_fraction);
            cl.read_scalar("neighborhood_along_weight_decay", c.neighborhood_along_weight_decay);
            cl.read_scalar("neighborhood_perp_quality_offset", c.neighborhood_perp_quality_offset);
            cl.read_scalar(
                "neighborhood_contrast_quality_offset",
                c.neighborhood_contrast_quality_offset
            );
            cl.read_scalar("neighborhood_min_contrast", c.neighborhood_min_contrast);
            cl.read_scalar("neighborhood_same_rail_blend", c.neighborhood_same_rail_blend);
            cl.read_scalar("neighborhood_prob_clamp_min", c.neighborhood_prob_clamp_min);
            cl.read_scalar("neighborhood_prob_clamp_max", c.neighborhood_prob_clamp_max);
            cl.read_scalar("nominal_width_min_cross_prob", c.nominal_width_min_cross_prob);
            cl.read_scalar("nominal_width_min_edges", c.nominal_width_min_edges);
            cl.read_length_m("nominal_width_clamp_min_m", c.nominal_width_clamp_min);
            cl.read_length_m("nominal_width_clamp_max_m", c.nominal_width_clamp_max);
            cl.read_scalar(
                "min_confirmed_landmarks_before_fallback",
                c.min_confirmed_landmarks_before_fallback
            );
            cl.read_scalar("confident_raw_color_upper", c.confident_raw_color_upper);
            cl.read_scalar("confident_raw_color_lower", c.confident_raw_color_lower);
            cl.read_scalar("pos_corroboration_upper", c.pos_corroboration_upper);
            cl.read_scalar("pos_corroboration_lower", c.pos_corroboration_lower);
            cl.read_scalar("strong_conflict_neigh_lower", c.strong_conflict_neigh_lower);
            cl.read_scalar("strong_conflict_neigh_upper", c.strong_conflict_neigh_upper);
            cl.read_scalar("strong_conflict_color_weight", c.strong_conflict_color_weight);
            cl.read_scalar("strong_conflict_neigh_boost", c.strong_conflict_neigh_boost);
            cl.read_scalar(
                "gate_resolved_unknown_probability",
                c.gate_resolved_unknown_probability
            );
            cl.read_scalar(
                "cold_start_min_confirmed_landmarks",
                c.cold_start_min_confirmed_landmarks
            );
        });

        r.read_section("scoring", [&](MapReader& sc) {
            auto& s = p.scoring;
            sc.read_scalar("single_gate_fallback_score", s.single_gate_fallback_score);
            sc.read_scalar("single_gate_total_penalty", s.single_gate_total_penalty);
            sc.read_scalar("step_regularization_sigma_scale", s.step_regularization_sigma_scale);
            sc.read_scalar("crossing_rail_penalty", s.crossing_rail_penalty);
            sc.read_scalar("geom_align0_weight", s.geom_align0_weight);
            sc.read_scalar("geom_align1_weight", s.geom_align1_weight);
            sc.read_scalar("geom_step_reg_weight", s.geom_step_reg_weight);
            sc.read_scalar("width_continuity_variance_m2", s.width_continuity_variance_m2);
            sc.read_scalar("two_gate_continuity_fallback", s.two_gate_continuity_fallback);
            sc.read_scalar("turn_continuity_decay", s.turn_continuity_decay);
            sc.read_scalar("width_score_proximity_weight", s.width_score_proximity_weight);
            sc.read_scalar("coverage_saturation_gates", s.coverage_saturation_gates);
            sc.read_scalar("closed_loop_score_bonus", s.closed_loop_score_bonus);
            sc.read_scalar("trajectory_candidate_geom_bonus", s.trajectory_candidate_geom_bonus);
            sc.read_scalar("trajectory_candidate_total_bonus", s.trajectory_candidate_total_bonus);
            sc.read_scalar("min_relative_coverage_scale", s.min_relative_coverage_scale);
        });

        r.read_section("search", [&](MapReader& sh) {
            auto& s = p.search;
            sh.read_scalar("transition_delaunay_bonus", s.transition_delaunay_bonus);
            sh.read_scalar("transition_align_weight", s.transition_align_weight);
            sh.read_scalar("transition_quality_weight", s.transition_quality_weight);
            sh.read_scalar("transition_distance_penalty_per_m", s.transition_distance_penalty_per_m);
            sh.read_scalar("max_transitions_per_gate", s.max_transitions_per_gate);
            sh.read_length_m("seed_max_start_distance_m", s.seed_max_start_distance);
            sh.read_scalar("seed_min_dir_align", s.seed_min_dir_align);
            sh.read_scalar("seed_color_weight", s.seed_color_weight);
            sh.read_scalar("seed_width_weight", s.seed_width_weight);
            sh.read_scalar("seed_align_weight", s.seed_align_weight);
            sh.read_scalar("seed_distance_penalty_per_m", s.seed_distance_penalty_per_m);
            sh.read_scalar("reduced_beam_pose_threshold", s.reduced_beam_pose_threshold);
            sh.read_scalar("reduced_beam_width", s.reduced_beam_width);
            sh.read_scalar("max_beam_depth", s.max_beam_depth);
            sh.read_length_m("lookahead_min_forward_range_m", s.lookahead_min_forward_range);
            sh.read_length_m("lookahead_max_lateral_offset_m", s.lookahead_max_lateral_offset);
            sh.read_length_m("lookahead_bend_blend_min_fwd_m", s.lookahead_bend_blend_min_fwd);
            sh.read_scalar("lookahead_heading_blend_weight", s.lookahead_heading_blend_weight);
            sh.read_scalar("lookahead_min_align_cos", s.lookahead_min_align_cos);
            sh.read_length_m("lookahead_min_lr_projection_m", s.lookahead_min_lr_projection);
            sh.read_length_m("corridor_min_lr_projection_m", s.corridor_min_lr_projection);
            sh.read_length_m("corridor_max_cone_intrusion_m", s.corridor_max_cone_intrusion);
            sh.read_length_m("corridor_max_midpoint_lateral_m", s.corridor_max_midpoint_lateral);
            sh.read_scalar("lookahead_min_color_score", s.lookahead_min_color_score);
            sh.read_scalar("min_station_advance_ratio", s.min_station_advance_ratio);
            sh.read_length_m("local_kink_window_ds_m", s.local_kink_window_ds);
            sh.read_length_m("local_kink_window_dist_m", s.local_kink_window_dist);
            sh.read_length_m("backward_step_dot_threshold_m", s.backward_step_dot_threshold);
            sh.read_scalar("sharp_kink_min_cos", s.sharp_kink_min_cos);
            sh.read_length_m("adjacent_crossover_max_dist_m", s.adjacent_crossover_max_dist);
            sh.read_scalar("max_forward_delaunay_steps", s.max_forward_delaunay_steps);
            sh.read_length_m("forward_ext_min_ahead_dot_m", s.forward_ext_min_ahead_dot);
            sh.read_scalar("forward_ext_min_smooth_cos", s.forward_ext_min_smooth_cos);
            sh.read_length_m("closed_lap_trim_max_gap_m", s.closed_lap_trim_max_gap);
            sh.read_length_m("closed_lap_trim_dot_threshold_m", s.closed_lap_trim_dot_threshold);
            sh.read_length_m("slam_closed_max_gate_gap_m", s.slam_closed_max_gate_gap);
            sh.read_deg_angle("slam_closed_max_heading_diff_deg", s.slam_closed_max_heading_diff);
            sh.read_scalar("slam_closed_min_close_dot", s.slam_closed_min_close_dot);
            sh.read_scalar("map_only_min_close_dot", s.map_only_min_close_dot);
            sh.read_scalar(
                "smoothing_max_offset_width_fraction",
                s.smoothing_max_offset_width_fraction
            );
        });

        r.read_section("virtual_bridge", [&](MapReader& vb) {
            auto& v = p.virtual_bridge;
            vb.read_length_m("min_cone_dist_m", v.min_cone_dist);
            vb.read_length_m("max_cone_dist_m", v.max_cone_dist);
            vb.read_length_m("min_gap_length_floor_m", v.min_gap_length_floor);
            vb.read_scalar("min_gap_width_multiplier", v.min_gap_width_multiplier);
            vb.read_scalar("interior_proj_t_min", v.interior_proj_t_min);
            vb.read_scalar("interior_proj_t_max", v.interior_proj_t_max);
            vb.read_scalar("inward_offset_blend_weight", v.inward_offset_blend_weight);
            vb.read_length_m("merge_spacing_m", v.merge_spacing);
            vb.read_length_m("tail_heading_blend_max_dist_m", v.tail_heading_blend_max_dist);
            vb.read_scalar("tail_heading_blend_min_cos", v.tail_heading_blend_min_cos);
            vb.read_scalar("max_forward_steps", v.max_forward_steps);
            vb.read_length_m("fwd_min_station_m", v.fwd_min_station);
            vb.read_length_m("fwd_max_station_m", v.fwd_max_station);
            vb.read_length_m("fwd_max_dist_m", v.fwd_max_dist);
            vb.read_length_m("fwd_min_lateral_m", v.fwd_min_lateral);
            vb.read_length_m("fwd_max_lateral_m", v.fwd_max_lateral);
            vb.read_length_m("fwd_rail_min_step_m", v.fwd_rail_min_step);
            vb.read_length_m("fwd_rail_max_step_m", v.fwd_rail_max_step);
            vb.read_scalar("fwd_rail_min_cos", v.fwd_rail_min_cos);
            vb.read_length_m("fwd_virt_min_step_m", v.fwd_virt_min_step);
            vb.read_length_m("fwd_virt_max_step_m", v.fwd_virt_max_step);
            vb.read_scalar("fwd_virt_min_cos", v.fwd_virt_min_cos);
            vb.read_length_m("fwd_pair_max_stagger_m", v.fwd_pair_max_stagger);
            vb.read_scalar("fwd_pair_tan_blend_old", v.fwd_pair_tan_blend_old);
        });

        r.read_section("boundary_corridor", [&](MapReader& bc) {
            auto& b = p.boundary_corridor;
            bc.read_length_m("knot_spacing_m", b.knot_spacing);
            bc.read_scalar("min_knots", b.min_knots);
            bc.read_scalar("max_knots", b.max_knots);
            bc.read_scalar("smoothness_weight", b.smoothness_weight);
            bc.read_scalar("prior_weight", b.prior_weight);
            bc.read_length_m("huber_delta_m", b.huber_delta);
            bc.read_length_m("outlier_residual_threshold_m", b.outlier_residual_threshold);
            bc.read_length_m("min_interior_clearance_m", b.min_interior_clearance);
            bc.read_length_m("min_half_width_m", b.min_half_width);
            bc.read_length_m("max_half_width_m", b.max_half_width);
            bc.read_scalar("irls_iterations", b.irls_iterations);
            bc.read_scalar("min_curvature_clearance_ratio", b.min_curvature_clearance_ratio);
            bc.read_scalar("max_width_slope", b.max_width_slope);
            bc.read_length_m("gap_bridge_support_threshold_m", b.gap_bridge_support_threshold);
            bc.read_length_m(
                "max_endpoint_longitudinal_overshoot_m",
                b.max_endpoint_longitudinal_overshoot
            );
            bc.read_length_m("duplicate_reclassified_radius_m", b.duplicate_reclassified_radius);
            bc.read_length_m(
                "min_corridor_association_half_width_m",
                b.min_corridor_association_half_width
            );
            bc.read_scalar("corridor_association_width_scale", b.corridor_association_width_scale);
            bc.read_scalar(
                "unknown_cone_resolved_probability",
                b.unknown_cone_resolved_probability
            );
            bc.read_scalar("reclassified_cone_fit_weight", b.reclassified_cone_fit_weight);
            bc.read_scalar("local_extension_fit_weight", b.local_extension_fit_weight);
            bc.read_length_m("wrong_side_lateral_threshold_m", b.wrong_side_lateral_threshold);
            bc.read_length_m("projection_hint_window_m", b.projection_hint_window);
            bc.read_scalar("closing_seam_sample_margin_samples", b.closing_seam_sample_margin);
        });
    });

    // 12. UI
    top.read_section("ui", [&](MapReader& r) {
        auto& u = cfg.ui;
        r.read_scalar("window_width_px", u.window_width_px);
        r.read_scalar("window_height_px", u.window_height_px);
        r.read_scalar("max_coasting_frames", u.max_coasting_frames);
        r.read_scalar("ellipse_sigma", u.ellipse_sigma);
        r.read_speed_mps("max_color_speed_mps", u.max_color_speed);
        r.read_length_m("max_rail_segment_length_m", u.max_rail_segment_length);

        r.read_section("local_map", [&](MapReader& lm) {
            lm.read_length_m("min_x_m", u.local_map.min_x);
            lm.read_length_m("max_x_m", u.local_map.max_x);
            lm.read_length_m("half_y_m", u.local_map.half_y);
            lm.read_length_m("grid_step_m", u.local_map.grid_step);
        });

        r.read_section("global_map", [&](MapReader& gm) {
            gm.read_length_m("min_span_m", u.global_map.min_span);
            gm.read_length_m("margin_m", u.global_map.margin);
            gm.read_scalar(
                "closure_overlay_display_frames",
                u.global_map.closure_overlay_display_frames
            );
            gm.read_scalar(
                "recent_rejection_display_frames",
                u.global_map.recent_rejection_display_frames
            );
            gm.read_length_m("min_visible_shift_m", u.global_map.min_visible_shift);
        });

        r.read_section("track_3d", [&](MapReader& t3) {
            t3.read_section("chase_camera", [&](MapReader& cc) {
                double mx = utils::siValue(utils::x(u.track_3d.chase_camera.mount_position));
                double my = utils::siValue(utils::y(u.track_3d.chase_camera.mount_position));
                double mz = utils::siValue(utils::z(u.track_3d.chase_camera.mount_position));
                cc.read_scalar("mount_x_m", mx);
                cc.read_scalar("mount_y_m", my);
                cc.read_scalar("mount_z_m", mz);
                u.track_3d.chase_camera.mount_position = utils::pos3d(mx, my, mz);
                cc.read_deg_angle("roll_deg", u.track_3d.chase_camera.roll);
                cc.read_deg_angle("pitch_deg", u.track_3d.chase_camera.pitch);
                cc.read_deg_angle("yaw_deg", u.track_3d.chase_camera.yaw);
                cc.read_deg_angle("hfov_deg", u.track_3d.chase_camera.hfov);
                cc.read_length_m("near_clip_z_m", u.track_3d.chase_camera.near_clip_z);
                cc.read_length_m("far_clip_z_m", u.track_3d.chase_camera.far_clip_z);
            });
            t3.read_length_m("grid_step_m", u.track_3d.grid_step);
            t3.read_length_m("grid_half_span_m", u.track_3d.grid_half_span);
            t3.read_scalar("cone_visual_scale", u.track_3d.cone_visual_scale);
            t3.read_length_m("label_max_depth_m", u.track_3d.label_max_depth);
        });

        r.read_section("camera_overlay", [&](MapReader& co) {
            co.read_length_m("near_clip_z_m", u.camera_overlay.near_clip_z);
            co.read_length_m("far_clip_z_m", u.camera_overlay.far_clip_z);
            co.read_scalar("cone_top_radius_ratio", u.camera_overlay.cone_top_radius_ratio);
            co.read_scalar("screen_cull_margin_px", u.camera_overlay.screen_cull_margin_px);
            co.read_length_m(
                "track_boundary_z_offset_m",
                u.camera_overlay.track_boundary_z_offset
            );
            co.read_length_m("track_spline_z_offset_m", u.camera_overlay.track_spline_z_offset);
        });
    });

    top.finish();
    validate_system_config(cfg);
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

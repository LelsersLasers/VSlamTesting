#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

#include <yaml-cpp/yaml.h>

#include "camera/camera_calibration.hpp"
#include "estimator/slam_problem_builder.hpp"
#include "loop_closure/loop_closer.hpp"
#include "mapping/global_cone_map.hpp"
#include "odometry/monocular_odometry.hpp"
#include "perception/classic_cone_detector.hpp"
#include "perception/cone_detector.hpp"
#include "perception/yolo_cone_detector.hpp"
#include "planning/track_reconstructor.hpp"
#include "tracking/cone_tracker.hpp"
#include "ui/ui_config.hpp"

namespace config {

// Runtime CLI fallback defaults loaded from the top-level YAML configuration.
struct RuntimeConfig {
    std::string default_video_path{"input/chalmers_fsg24_trackdrive/video.mp4"};
    std::string default_camera_config_path{"input/chalmers_fsg24_trackdrive/camera_config.yaml"};
    double fallback_fps_hz{24.0};
};

// Strictness mode for YAML loading.
// - Strict: rejects both unknown keys and missing keys (verifies complete top-level config).
// - AllowDefaults: rejects unknown keys while allowing partial override files to inherit C++ defaults.
enum class ConfigLoadMode : uint8_t {
    Strict = 0,
    AllowDefaults = 1
};

// Unified top-level configuration aggregating all perception, mapping, tracking, odometry,
// loop-closure, factor-graph SLAM, track-planning, and UI visualization parameters.
struct SystemConfig {
    RuntimeConfig runtime{};
    perception::ConeGeometryConfig cone_geometry{};
    perception::YoloConeDetectorConfig yolo_detector{};
    perception::ClassicConeDetectorConfig classic_detector{};
    camera::UncertaintyConfig local_mapper{};
    tracking::ConeTrackerConfig cone_tracker{};
    odometry::OdometryConfig odometry{};
    mapping::GlobalMapConfig global_map{};
    loop_closure::LoopClosureConfig loop_closure{};
    estimator::SlamBackendConfig slam_backend{};
    planning::TrackReconstructorConfig track_reconstructor{};
    ui::UiConfig ui{};
};

// Loads and validates a SystemConfig from a parsed YAML root node.
// Throws std::runtime_error with the exact dotted key path on unknown keys, missing required keys,
// type mismatches, or invalid parameter ranges.
[[nodiscard]] SystemConfig load_system_config(
    const YAML::Node& root,
    ConfigLoadMode mode = ConfigLoadMode::Strict
);

// Loads and validates a SystemConfig from a YAML file path (e.g. "vslam_config.yaml").
[[nodiscard]] SystemConfig load_system_config(
    const std::filesystem::path& yaml_path,
    ConfigLoadMode mode = ConfigLoadMode::Strict
);

} // namespace config

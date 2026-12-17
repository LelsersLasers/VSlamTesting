#pragma once

#include <string>

#include <yaml-cpp/yaml.h>

#include "camera/camera_calibration.hpp"
#include "perception/roi_mask.hpp"

namespace config {

// Loads and validates camera intrinsics and extrinsics from a parsed camera_config.yaml root node.
[[nodiscard]] camera::CameraCalibration load_camera_calibration(const YAML::Node& root);

// Loads and validates camera intrinsics and extrinsics from a camera_config.yaml file path.
[[nodiscard]] camera::CameraCalibration load_camera_calibration(const std::string& yaml_path);

// Loads and validates ROI mask parameters from a parsed camera_config.yaml root node.
[[nodiscard]] perception::RoiConfig load_roi_config(const YAML::Node& root);

// Loads and validates ROI mask parameters from a camera_config.yaml file path.
[[nodiscard]] perception::RoiConfig load_roi_config(const std::string& yaml_path);

} // namespace config

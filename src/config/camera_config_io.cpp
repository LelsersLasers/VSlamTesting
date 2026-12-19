#include "config/camera_config_io.hpp"

#include <cmath>
#include <cstdint>
#include <format>
#include <stdexcept>

namespace config {

namespace {

template <typename T>
[[nodiscard]] T require_field(const YAML::Node& map, const char* section, const char* key) {
    if (!map || !map.IsMap()) {
        throw std::runtime_error(std::format("Camera config missing '{}' mapping.", section));
    }
    const YAML::Node child = map[key];
    if (!child || !child.IsDefined() || child.IsNull()) {
        throw std::runtime_error(
            std::format("Camera config missing required key '{}.{}'.", section, key)
        );
    }
    try {
        return child.as<T>();
    } catch (const YAML::Exception& ex) {
        throw std::runtime_error(
            std::format("Camera config invalid type at '{}.{}': {}", section, key, ex.what())
        );
    }
}

} // namespace

camera::CameraCalibration load_camera_calibration(const YAML::Node& root) {
    if (!root || !root.IsMap()) {
        throw std::runtime_error("Camera config root must be a YAML mapping.");
    }
    const YAML::Node intr = root["intrinsics"];
    const YAML::Node extr = root["extrinsics"];

    camera::CameraCalibration cal;
    cal.fx_px = require_field<double>(intr, "intrinsics", "fx");
    cal.fy_px = require_field<double>(intr, "intrinsics", "fy");
    cal.cx_px = require_field<double>(intr, "intrinsics", "cx");
    cal.cy_px = require_field<double>(intr, "intrinsics", "cy");
    const double hfov_deg = require_field<double>(intr, "intrinsics", "hfov_deg");
    cal.hfov = utils::degAngle(hfov_deg);

    const double x_m = require_field<double>(extr, "extrinsics", "x_m");
    const double y_m = require_field<double>(extr, "extrinsics", "y_m");
    const double z_m = require_field<double>(extr, "extrinsics", "z_m");
    cal.position = utils::pos3d(x_m, y_m, z_m);
    const double roll_deg = require_field<double>(extr, "extrinsics", "roll_deg");
    const double pitch_deg = require_field<double>(extr, "extrinsics", "pitch_deg");
    const double yaw_deg = require_field<double>(extr, "extrinsics", "yaw_deg");
    cal.roll = utils::degAngle(roll_deg);
    cal.pitch = utils::degAngle(pitch_deg);
    cal.yaw = utils::degAngle(yaw_deg);
    if (extr["metric_scale_verified"].IsDefined() && !extr["metric_scale_verified"].IsNull()) {
        try {
            cal.metric_scale_verified = extr["metric_scale_verified"].as<bool>();
        } catch (const YAML::Exception& ex) {
            throw std::runtime_error(
                std::format("Camera config invalid bool at 'extrinsics.metric_scale_verified': {}", ex.what())
            );
        }
    }

    if (!std::isfinite(cal.fx_px) || cal.fx_px <= 0.0 ||
        !std::isfinite(cal.fy_px) || cal.fy_px <= 0.0) {
        throw std::runtime_error("Camera config intrinsics.fx and intrinsics.fy must be finite > 0.");
    }
    if (!std::isfinite(cal.cx_px) || !std::isfinite(cal.cy_px)) {
        throw std::runtime_error("Camera config intrinsics.cx and intrinsics.cy must be finite.");
    }
    if (!std::isfinite(hfov_deg) || hfov_deg <= 0.0 || hfov_deg >= 180.0) {
        throw std::runtime_error("Camera config intrinsics.hfov_deg must lie in (0, 180).");
    }
    if (!std::isfinite(x_m) || !std::isfinite(y_m) || !std::isfinite(z_m) || z_m <= 0.0) {
        throw std::runtime_error("Camera config extrinsics.(x_m, y_m, z_m) must be finite with z_m > 0.");
    }
    if (!std::isfinite(roll_deg) || !std::isfinite(pitch_deg) || !std::isfinite(yaw_deg)) {
        throw std::runtime_error("Camera config extrinsics.(roll_deg, pitch_deg, yaw_deg) must be finite.");
    }
    return cal;
}

camera::CameraCalibration load_camera_calibration(const std::string& yaml_path) {
    return load_camera_calibration(YAML::LoadFile(yaml_path));
}

perception::RoiConfig load_roi_config(const YAML::Node& root) {
    if (!root || !root.IsMap()) {
        throw std::runtime_error("ROI config root must be a YAML mapping.");
    }
    const YAML::Node video_node = root["video"];
    const YAML::Node roi_node = root["roi"];

    perception::RoiConfig cfg;
    cfg.width = require_field<int32_t>(video_node, "video", "width");
    cfg.height = require_field<int32_t>(video_node, "video", "height");
    cfg.horizon_y = require_field<int32_t>(roi_node, "roi", "horizon_y");
    if (cfg.width <= 0 || cfg.height <= 0) {
        throw std::runtime_error("ROI config video.width and video.height must be > 0.");
    }
    if (cfg.horizon_y < 0 || cfg.horizon_y > cfg.height) {
        throw std::runtime_error("ROI config roi.horizon_y must lie in [0, video.height].");
    }

    const YAML::Node poly = roi_node["ego_polygon"];
    if (poly && poly.IsDefined() && !poly.IsNull()) {
        if (!poly.IsSequence()) {
            throw std::runtime_error("ROI config roi.ego_polygon must be a YAML sequence.");
        }
        for (const YAML::Node& pt : poly) {
            if (!pt.IsSequence() || pt.size() < 2) {
                throw std::runtime_error(
                    "ROI config roi.ego_polygon entries must be [x, y] pairs."
                );
            }
            cfg.ego_polygon.emplace_back(pt[0].as<int32_t>(), pt[1].as<int32_t>());
        }
    }

    return cfg;
}

perception::RoiConfig load_roi_config(const std::string& yaml_path) {
    return load_roi_config(YAML::LoadFile(yaml_path));
}

} // namespace config

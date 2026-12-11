#include "perception/roi_mask.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <opencv2/imgproc.hpp>

namespace perception {

// Builds an 8-bit single-channel mask where $M(u, v) = 0$ in the skybox and ego polygon.
static cv::Mat build_binary_mask(const RoiConfig& config) {
    if (config.width <= 0 || config.height <= 0) {
        return {};
    }
    cv::Mat mask(
        config.height,
        config.width,
        CV_8UC1,
        cv::Scalar(255)
    );

    const int32_t horizon_cutoff = std::clamp(config.horizon_y, int32_t{0}, config.height);
    if (horizon_cutoff > 0) {
        mask.rowRange(0, horizon_cutoff).setTo(cv::Scalar(0));
    }

    if (!config.ego_polygon.empty()) {
        const std::vector<std::vector<cv::Point>> polygons{config.ego_polygon};
        cv::fillPoly(
            mask,
            polygons,
            cv::Scalar(0)
        );
    }

    return mask;
}

RoiConfig load_roi_config(const YAML::Node& root) {
    const YAML::Node video_node = root["video"];
    const YAML::Node roi_node = root["roi"];

    RoiConfig config;
    config.width = video_node["width"].as<int32_t>();
    config.height = video_node["height"].as<int32_t>();
    config.horizon_y = roi_node["horizon_y"].as<int32_t>();

    for (const YAML::Node& pt : roi_node["ego_polygon"]) {
        config.ego_polygon.emplace_back(
            pt[0].as<int32_t>(),
            pt[1].as<int32_t>()
        );
    }

    return config;
}

RoiConfig load_roi_config(const std::string& yaml_path) {
    return load_roi_config(YAML::LoadFile(yaml_path));
}

RoiMask::RoiMask(const RoiConfig& config)
    : binary_mask(build_binary_mask(config)) {}

cv::Mat RoiMask::apply(const cv::Mat& frame) const {
    if (this->binary_mask.empty() || frame.empty()) {
        return {};
    }

    cv::Mat masked = cv::Mat::zeros(frame.size(), frame.type());
    if (frame.size() == this->binary_mask.size()) {
        frame.copyTo(masked, this->binary_mask);
    } else {
        // Resize mask with nearest-neighbor interpolation when video resolution differs from config.
        cv::Mat resized_mask;
        cv::resize(
            this->binary_mask,
            resized_mask,
            frame.size(),
            0.0,
            0.0,
            cv::INTER_NEAREST
        );
        frame.copyTo(masked, resized_mask);
    }
    return masked;
}

const cv::Mat& RoiMask::mask() const noexcept {
    return this->binary_mask;
}

bool RoiMask::is_pixel_unmasked(
    double u_px,
    double v_px,
    int32_t border_margin_px
) const noexcept {
    if (this->binary_mask.empty() || !std::isfinite(u_px) || !std::isfinite(v_px)) {
        return false;
    }

    const int32_t margin = std::max<int32_t>(0, border_margin_px);
    const int32_t w = this->binary_mask.cols;
    const int32_t h = this->binary_mask.rows;
    if (w <= 2 * margin || h <= 2 * margin) {
        return false;
    }

    const double min_u = static_cast<double>(margin);
    const double max_u = static_cast<double>(w - 1 - margin);
    const double min_v = static_cast<double>(margin);
    const double max_v = static_cast<double>(h - 1 - margin);
    if (u_px < min_u || u_px > max_u || v_px < min_v || v_px > max_v) {
        return false;
    }

    const auto u = static_cast<int32_t>(std::lround(u_px));
    const auto v = static_cast<int32_t>(std::lround(v_px));
    if (u < margin || u >= w - margin || v < margin || v >= h - margin) {
        return false;
    }

    if (this->binary_mask.at<uint8_t>(v, u) == 0) {
        return false;
    }
    if (margin > 0) {
        if (this->binary_mask.at<uint8_t>(v, u - margin) == 0 ||
            this->binary_mask.at<uint8_t>(v, u + margin) == 0 ||
            this->binary_mask.at<uint8_t>(v - margin, u) == 0 ||
            this->binary_mask.at<uint8_t>(v + margin, u) == 0) {
            return false;
        }
    }
    return true;
}

} // namespace perception

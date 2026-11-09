#include "perception/roi_mask.hpp"

#include <algorithm>
#include <cstdint>

#include <opencv2/imgproc.hpp>

namespace perception {

// Builds an 8-bit single-channel mask where $M(u, v) = 0$ in the skybox and ego polygon.
static cv::Mat build_binary_mask(const RoiConfig& config) {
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

} // namespace perception

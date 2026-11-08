#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace perception {

struct RoiConfig {
    int32_t width{0};
    int32_t height{0};
    int32_t horizon_y{0};
    std::vector<cv::Point> ego_polygon{};
};

[[nodiscard]] RoiConfig load_roi_config(const std::string& yaml_path);

class RoiMask {
public:
    explicit RoiMask(const RoiConfig& config);

    [[nodiscard]] cv::Mat apply(const cv::Mat& frame) const;
    [[nodiscard]] const cv::Mat& mask() const noexcept;

private:
    cv::Mat binary_mask;
};

} // namespace perception

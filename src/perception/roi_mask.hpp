#pragma once

#include <vector>

#include <opencv2/core.hpp>

namespace perception {

struct RoiConfig {
    int width{1920};
    int height{1080};
    int horizon_y{235};
    std::vector<cv::Point> ego_polygon{
        {150, 1080},
        {150, 710},
        {260, 515},
        {500, 515},
        {650, 590},
        {880, 590},
        {1050, 550},
        {1265, 550},
        {1310, 760},
        {1310, 1080},
    };
};

class RoiMask {
public:
    explicit RoiMask(const RoiConfig& config = RoiConfig{});

    [[nodiscard]] cv::Mat apply(const cv::Mat& frame) const;
    [[nodiscard]] const cv::Mat& mask() const noexcept;

private:
    cv::Mat binary_mask;
};

} // namespace perception

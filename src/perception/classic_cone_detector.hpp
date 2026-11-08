#pragma once

#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>

#include "perception/cone_detector.hpp"

namespace perception {

struct ClassicConeDetectorConfig {
    int32_t horizon_y{250};
    double min_blob_area{18.0};
    double min_cone_area{35.0};
    int32_t min_width{5};
    int32_t min_height{8};
    float min_aspect_ratio{1.05f};
    float max_aspect_ratio{2.80f};
    float min_fill_ratio{0.28f};
    float max_fill_ratio{0.85f};
};

class ClassicConeDetector final : public IConeDetector {
public:
    explicit ClassicConeDetector(const ClassicConeDetectorConfig& config = {});

    [[nodiscard]] std::vector<ConeDetection> detect(const cv::Mat& frame_bgr) override;
    [[nodiscard]] const char* name() const noexcept override;

private:
    ClassicConeDetectorConfig config;
    cv::Mat kernel_open;
    cv::Mat kernel_close;
};

} // namespace perception

#pragma once

#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>

namespace perception {

enum class ConeColor : uint8_t {
    Blue = 0,
    Yellow = 1,
    Orange = 2,
    BigOrange = 3,
    Unknown = 4
};

struct ConeDetection {
    cv::Rect bbox;
    ConeColor color{ConeColor::Unknown};
    float confidence{0.0f};

    [[nodiscard]] cv::Point2f base_center() const noexcept {
        return cv::Point2f(
            static_cast<float>(this->bbox.x) + 0.5f * static_cast<float>(this->bbox.width),
            static_cast<float>(this->bbox.y + this->bbox.height)
        );
    }
};

class IConeDetector {
public:
    virtual ~IConeDetector() = default;

    [[nodiscard]] virtual std::vector<ConeDetection> detect(const cv::Mat& frame_bgr) = 0;
    [[nodiscard]] virtual const char* name() const noexcept = 0;
};

[[nodiscard]] cv::Scalar cone_color_to_bgr(ConeColor color) noexcept;
[[nodiscard]] const char* cone_color_to_label(ConeColor color) noexcept;
[[nodiscard]] cv::Mat draw_cone_detections(
    const cv::Mat& frame_bgr,
    const std::vector<ConeDetection>& detections
);

} // namespace perception

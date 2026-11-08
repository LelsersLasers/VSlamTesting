#pragma once

#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>

namespace perception {

// Formula Student cone color classes.
enum class ConeColor : uint8_t {
    Blue = 0,
    Yellow = 1,
    Orange = 2,
    BigOrange = 3,
    Unknown = 4
};

// Single 2D cone bounding-box detection in image coordinates.
struct ConeDetection {
    cv::Rect bbox;
    ConeColor color{ConeColor::Unknown};
    float confidence{0.0f};

    // Returns the bottom-center pixel of the bounding box for ground-plane projection.
    [[nodiscard]] cv::Point2f base_center() const noexcept {
        return cv::Point2f(
            static_cast<float>(this->bbox.x) + 0.5f * static_cast<float>(this->bbox.width),
            static_cast<float>(this->bbox.y + this->bbox.height)
        );
    }
};

// Shared interface implemented by all 2D cone detection backends.
class IConeDetector {
public:
    virtual ~IConeDetector() = default;

    // Runs cone detection on a BGR frame and returns detected 2D bounding boxes.
    [[nodiscard]] virtual std::vector<ConeDetection> detect(const cv::Mat& frame_bgr) = 0;

    // Returns the display name of the detector implementation.
    [[nodiscard]] virtual const char* name() const noexcept = 0;
};

// Maps a ConeColor enum value to its corresponding BGR visualization color.
[[nodiscard]] cv::Scalar cone_color_to_bgr(ConeColor color) noexcept;

// Maps a ConeColor enum value to a short human-readable string label.
[[nodiscard]] const char* cone_color_to_label(ConeColor color) noexcept;

// Returns a copy of frame_bgr annotated with bounding boxes, base keypoints, and labels.
[[nodiscard]] cv::Mat draw_cone_detections(
    const cv::Mat& frame_bgr,
    const std::vector<ConeDetection>& detections
);

} // namespace perception

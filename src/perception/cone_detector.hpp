#pragma once

#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>

#include "utils/ids.hpp"

namespace perception {

// Formula Student cone color classes.
enum class ConeColor : uint8_t {
    Blue = 0,
    Yellow = 1,
    Orange = 2,
    BigOrange = 3,
    Unknown = 4
};

// 8-bit RGB color triplet shared by OpenCV and ImGui rendering.
struct RgbColor {
    uint8_t r{200};
    uint8_t g{200};
    uint8_t b{200};
};

// Single 2D cone bounding-box detection in image coordinates.
struct ConeDetection {
    utils::DetectionId id{};
    cv::Rect bbox{};
    cv::Point2f base_uv{0.0f, 0.0f};
    ConeColor color{ConeColor::Unknown};
    float confidence{0.0f};

    // Returns the bottom-center pixel $\mathbf{p}_b = (u_b, v_b)$ for ground-plane projection.
    [[nodiscard]] cv::Point2f base_center() const noexcept {
        if (this->base_uv.x != 0.0f || this->base_uv.y != 0.0f) {
            return this->base_uv;
        }
        // $$ u_b = x + \frac{w}{2}, \quad v_b = y + h $$
        return cv::Point2f(
            static_cast<float>(this->bbox.x) + 0.5f * static_cast<float>(this->bbox.width),
            static_cast<float>(this->bbox.y + this->bbox.height)
        );
    }
};

// Assigns sequential 1-based DetectionIds to a vector of frame detections.
inline void assign_detection_ids(std::vector<ConeDetection>& detections) noexcept {
    for (size_t i = 0; i < detections.size(); ++i) {
        detections[i].id = utils::DetectionId{static_cast<uint64_t>(i + 1)};
    }
}

// Shared interface implemented by all 2D cone detection backends.
class IConeDetector {
public:
    virtual ~IConeDetector() = default;

    // Runs cone detection on a BGR frame and returns detected 2D bounding boxes.
    [[nodiscard]] virtual std::vector<ConeDetection> detect(const cv::Mat& frame_bgr) = 0;

    // Returns the display name of the detector implementation.
    [[nodiscard]] virtual const char* name() const noexcept = 0;
};

// Maps a ConeColor enum value to its canonical RGB visualization color.
[[nodiscard]] constexpr RgbColor cone_color_to_rgb(ConeColor color) noexcept {
    switch (color) {
        case ConeColor::Blue:
            return RgbColor{20, 110, 255};
        case ConeColor::Yellow:
            return RgbColor{255, 230, 0};
        case ConeColor::Orange:
            return RgbColor{255, 140, 0};
        case ConeColor::BigOrange:
            return RgbColor{255, 65, 0};
        case ConeColor::Unknown:
            return RgbColor{200, 200, 200};
    }
    return RgbColor{200, 200, 200};
}

// Maps a ConeColor enum value to its corresponding OpenCV BGR scalar.
[[nodiscard]] cv::Scalar cone_color_to_bgr(ConeColor color) noexcept;

// Maps a ConeColor enum value to a short human-readable string label.
[[nodiscard]] const char* cone_color_to_label(ConeColor color) noexcept;

// Returns a copy of frame_bgr annotated with bounding boxes, base keypoints, and labels.
[[nodiscard]] cv::Mat draw_cone_detections(
    const cv::Mat& frame_bgr,
    const std::vector<ConeDetection>& detections
);

} // namespace perception

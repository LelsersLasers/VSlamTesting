#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <opencv2/core.hpp>

#include "utils/cone_types.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace perception {

using utils::ConeColor;
using utils::SMALL_CONE_HEIGHT;
using utils::SMALL_CONE_BASE_RADIUS;
using utils::BIG_ORANGE_CONE_HEIGHT;
using utils::BIG_ORANGE_CONE_BASE_RADIUS;
using utils::ConeGeometryConfig;
using utils::ColorEvidence;
using utils::ColorEstimate;
using utils::is_orange_family;
using utils::are_cone_colors_compatible;
using utils::ColorMatchConfig;
using utils::compute_color_match_penalty;
using utils::accumulate_color_evidence;
using utils::merge_color_evidence;
using utils::RgbColor;
using utils::cone_color_to_rgb;
using utils::cone_color_to_label;

// Single 2D cone bounding-box detection in image coordinates.
struct ConeDetection {
    utils::DetectionId id{};
    cv::Rect bbox{};
    std::optional<cv::Point2f> base_uv{};
    ConeColor color{ConeColor::Unknown};
    float confidence{0.0f};

    // Returns the bottom-center pixel $\mathbf{p}_b = (u_b, v_b)$ for ground-plane projection.
    [[nodiscard]] cv::Point2f base_center() const noexcept {
        if (this->base_uv.has_value()) {
            return *this->base_uv;
        }
        return cv::Point2f(
            static_cast<float>(this->bbox.x) + 0.5f * static_cast<float>(this->bbox.width),
            static_cast<float>(this->bbox.y + this->bbox.height)
        );
    }
};

// Returns detections with sequential 1-based DetectionIds assigned.
[[nodiscard]] inline std::vector<ConeDetection> with_assigned_detection_ids(
    std::vector<ConeDetection> detections
) noexcept {
    for (size_t i = 0; i < detections.size(); ++i) {
        detections[i].id = utils::DetectionId{static_cast<uint64_t>(i + 1)};
    }
    return detections;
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

// Maps a ConeColor enum value to its corresponding OpenCV BGR scalar.
[[nodiscard]] cv::Scalar cone_color_to_bgr(ConeColor color) noexcept;

} // namespace perception

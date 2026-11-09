#include "perception/cone_detector.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <string>

#include <opencv2/imgproc.hpp>

namespace perception {

cv::Scalar cone_color_to_bgr(ConeColor color) noexcept {
    const RgbColor rgb = cone_color_to_rgb(color);
    return cv::Scalar(rgb.b, rgb.g, rgb.r);
}

const char* cone_color_to_label(ConeColor color) noexcept {
    switch (color) {
        case ConeColor::Blue:
            return "Blue";
        case ConeColor::Yellow:
            return "Yellow";
        case ConeColor::Orange:
            return "Orange";
        case ConeColor::BigOrange:
            return "BigOrange";
        case ConeColor::Unknown:
            return "Unknown";
    }
    return "Unknown";
}

cv::Mat draw_cone_detections(
    const cv::Mat& frame_bgr,
    const std::vector<ConeDetection>& detections
) {
    // Clone input frame so drawing does not mutate the caller's buffer.
    cv::Mat annotated = frame_bgr.clone();
    if (annotated.empty()) {
        return annotated;
    }

    for (const ConeDetection& det : detections) {
        // Draw class-colored 2D bounding box around the cone.
        const cv::Scalar color = cone_color_to_bgr(det.color);
        cv::rectangle(annotated, det.bbox, color, 2, cv::LINE_AA);

        // Draw green dot at the ground-contact base keypoint.
        const cv::Point2f base_pt = det.base_center();
        const cv::Point base_px(
            std::clamp(static_cast<int32_t>(std::lround(base_pt.x)), 0, annotated.cols - 1),
            std::clamp(static_cast<int32_t>(std::lround(base_pt.y)), 0, annotated.rows - 1)
        );
        cv::circle(annotated, base_px, 4, cv::Scalar(0, 255, 0), -1, cv::LINE_AA);

        // Render cone class and confidence score above the top-left corner.
        const std::string label = std::format(
            "{} {:.2f}",
            cone_color_to_label(det.color),
            det.confidence
        );
        const int32_t label_y = std::max(16, det.bbox.y - 5);
        cv::putText(
            annotated,
            label,
            cv::Point(det.bbox.x, label_y),
            cv::FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            2,
            cv::LINE_AA
        );
    }

    return annotated;
}

} // namespace perception

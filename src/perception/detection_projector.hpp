#pragma once

#include <span>
#include <vector>

#include "camera/ground_projector.hpp"
#include "perception/cone_detector.hpp"

namespace perception {

// Adapts OpenCV-based ConeDetections to OpenCV-free ConeDetection2d and projects them onto the ground plane.
[[nodiscard]] inline std::vector<camera::LocalConeObservation> project_detections_to_ground(
    const camera::GroundProjector& projector,
    std::span<const ConeDetection> detections
) {
    std::vector<camera::ConeDetection2d> adapted;
    adapted.reserve(detections.size());
    for (const ConeDetection& det : detections) {
        std::optional<camera::PixelPoint> base_uv{};
        if (det.base_uv.has_value()) {
            base_uv = camera::PixelPoint{.x = det.base_uv->x, .y = det.base_uv->y};
        }
        adapted.push_back(camera::ConeDetection2d{
            .id = det.id,
            .bbox = camera::ImageRect{
                .x = det.bbox.x,
                .y = det.bbox.y,
                .width = det.bbox.width,
                .height = det.bbox.height
            },
            .base_uv = base_uv,
            .color = det.color,
            .confidence = det.confidence
        });
    }
    return projector.project(adapted);
}

} // namespace perception

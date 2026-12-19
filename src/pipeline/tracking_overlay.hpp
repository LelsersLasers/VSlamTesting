#pragma once

#include <cstdint>
#include <span>

#include <opencv2/core.hpp>

#include "camera/camera_calibration.hpp"
#include "camera/ground_projector.hpp"
#include "tracking/cone_tracker.hpp"

namespace pipeline {

// Renders 2D cone detections annotated with temporal TrackIds, lifecycle states,
// predicted-to-measured pixel innovation vectors, and ambiguity warnings.
[[nodiscard]] cv::Mat draw_tracking_overlay(
    const cv::Mat& frame_bgr,
    std::span<const camera::ConeDetection2d> raw_detections,
    const tracking::TrackingResult& tracking_result,
    const camera::GroundProjector& local_mapper,
    uint32_t max_coasting_frames = 2
);

} // namespace pipeline

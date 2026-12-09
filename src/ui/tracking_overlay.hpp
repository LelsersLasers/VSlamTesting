#pragma once

#include <vector>

#include <opencv2/core.hpp>

#include "mapping/local_cone_mapper.hpp"
#include "perception/cone_detector.hpp"
#include "tracking/cone_tracker.hpp"

namespace ui {

// Renders 2D cone detections annotated with temporal TrackIds, lifecycle states,
// predicted-to-measured pixel innovation vectors, and ambiguity warnings.
[[nodiscard]] cv::Mat draw_tracking_overlay(
    const cv::Mat& frame_bgr,
    const std::vector<perception::ConeDetection>& raw_detections,
    const tracking::TrackingResult& tracking_result,
    const mapping::LocalConeMapper& local_mapper,
    uint32_t max_coasting_frames = 2
);

} // namespace ui

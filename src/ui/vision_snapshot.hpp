#pragma once

#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>

#include "mapping/local_cone_mapper.hpp"
#include "tracking/cone_tracker.hpp"

namespace ui {

// Immutable, versioned per-frame snapshot of video perception, local mapping, and temporal tracking
// published from the vision pipeline thread to the UI render thread.
struct VisionSnapshot {
    uint64_t sequence{0};
    uint64_t frame_index{0};
    double compute_ms{0.0};

    cv::Mat original_bgr{};
    cv::Mat masked_bgr{};
    cv::Mat detections_bgr{};

    std::vector<mapping::LocalConeObservation> local_cones{};
    std::vector<tracking::ConeTrack> tracks{};
    std::vector<tracking::ObservationAssociation> associations{};
    tracking::TrackingDiagnostics diagnostics{};
};

} // namespace ui

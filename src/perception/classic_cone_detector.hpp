#pragma once

#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>

#include "perception/cone_detector.hpp"
#include "perception/roi_mask.hpp"

namespace perception {

// Tunable thresholds for the classical HSV + contour shape cone detector.
struct ClassicConeDetectorConfig {
    int32_t horizon_y{0};
    double min_blob_area{18.0};
    double min_cone_area{35.0};
    int32_t min_width{5};
    int32_t min_height{8};
    float min_aspect_ratio{1.05f};
    float max_aspect_ratio{2.80f};
    float min_fill_ratio{0.28f};
    float max_fill_ratio{0.85f};

    int32_t min_stripe_vertical_overlap_px{-4};
    int32_t min_stripe_gap_allowance_px{14};
    float stripe_gap_height_scale{1.8f};
    int32_t stripe_center_dx_margin_px{4};

    float reference_frame_height_px{1080.0f};
    float min_expected_height_base_px{7.0f};
    float min_expected_height_slope_px{45.0f};
    float max_expected_height_base_px{28.0f};
    float max_expected_height_slope_px{250.0f};
    float big_orange_height_base_px{16.0f};
    float big_orange_height_slope_px{135.0f};
    float confidence_fill_scale{1.4f};
    float max_confidence{0.99f};
};

// Classical computer-vision cone detector using HSV segmentation and stripe-bridging geometry.
class ClassicConeDetector final : public IConeDetector {
public:
    // Initializes morphological kernels and stores detector thresholds.
    explicit ClassicConeDetector(const ClassicConeDetectorConfig& config = {});

    // Initializes the detector with horizon_y and frame height from a parsed RoiConfig.
    explicit ClassicConeDetector(
        const RoiConfig& roi_config,
        ClassicConeDetectorConfig config = {}
    );

    // Detects cones via HSV thresholding, vertical tip/base pairing, and shape filtering.
    [[nodiscard]] std::vector<ConeDetection> detect(const cv::Mat& frame_bgr) override;

    // Returns the display name of the classical CV cone detector.
    [[nodiscard]] const char* name() const noexcept override;

private:
    ClassicConeDetectorConfig config;
    cv::Mat kernel_open;
    cv::Mat kernel_close;
};

} // namespace perception

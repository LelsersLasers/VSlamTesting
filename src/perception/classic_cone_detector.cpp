#include "perception/classic_cone_detector.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace perception {

namespace {

// Represents a contiguous same-color contour region before or after stripe pairing.
struct ColorBlob {
    cv::Rect rect{};
    double area{0.0};
};

// Extracts contours from a binary color mask and filters out small noise or skybox blobs.
[[nodiscard]] std::vector<ColorBlob> extract_raw_blobs(
    const cv::Mat& binary_mask,
    const ClassicConeDetectorConfig& config
) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(
        binary_mask,
        contours,
        cv::RETR_EXTERNAL,
        cv::CHAIN_APPROX_SIMPLE
    );

    std::vector<ColorBlob> raw_blobs;
    for (const auto& contour : contours) {
        const double area = cv::contourArea(contour);
        if (area < config.min_blob_area) {
            continue;
        }
        const cv::Rect rect = cv::boundingRect(contour);
        if (rect.y < config.horizon_y) {
            continue;
        }
        raw_blobs.push_back(ColorBlob{
            .rect = rect,
            .area = area
        });
    }

    // Sort blobs from top to bottom so cone tips are processed before bases.
    std::ranges::sort(raw_blobs, [](const ColorBlob& a, const ColorBlob& b) {
        return a.rect.y < b.rect.y;
    });
    return raw_blobs;
}

// Finds the closest unconsumed lower contour segment aligned beneath combined_rect.
[[nodiscard]] std::optional<size_t> find_next_stripe_segment(
    const cv::Rect& combined_rect,
    int32_t last_segment_width,
    const std::vector<ColorBlob>& raw_blobs,
    const std::vector<uint8_t>& consumed,
    size_t start_idx,
    const ClassicConeDetectorConfig& config
) noexcept {
    std::optional<size_t> best_j{};
    int32_t best_dist = std::numeric_limits<int32_t>::max();
    const int32_t top_cx = combined_rect.x + combined_rect.width / 2;
    const int32_t max_gap = std::max(
        config.min_stripe_gap_allowance_px,
        static_cast<int32_t>(
            static_cast<float>(combined_rect.height) * config.stripe_gap_height_scale
        )
    );

    for (size_t j = start_idx; j < raw_blobs.size(); ++j) {
        if (consumed[j] != 0) {
            continue;
        }
        const cv::Rect& cand = raw_blobs[j].rect;
        const int32_t bot_cx = cand.x + cand.width / 2;
        const int32_t dx = std::abs(top_cx - bot_cx);
        const int32_t vertical_gap = cand.y - (combined_rect.y + combined_rect.height);
        const int32_t max_dx =
            std::max(combined_rect.width, cand.width) / 2 + config.stripe_center_dx_margin_px;

        if (vertical_gap >= config.min_stripe_vertical_overlap_px &&
            vertical_gap <= max_gap &&
            dx <= max_dx &&
            cand.width + config.stripe_min_width_tolerance_px >= last_segment_width) {
            const int32_t dist = std::max(0, vertical_gap) + dx;
            if (dist < best_dist) {
                best_dist = dist;
                best_j = j;
            }
        }
    }

    return best_j;
}

// Iteratively chains vertically aligned segments (supporting 1-stripe small and 2-stripe big cones).
[[nodiscard]] std::vector<ColorBlob> pair_vertically_split_blobs(
    const std::vector<ColorBlob>& raw_blobs,
    const ClassicConeDetectorConfig& config
) {
    std::vector<ColorBlob> paired_blobs;
    paired_blobs.reserve(raw_blobs.size());
    std::vector<uint8_t> consumed(raw_blobs.size(), 0);

    for (size_t i = 0; i < raw_blobs.size(); ++i) {
        if (consumed[i] != 0) {
            continue;
        }
        cv::Rect combined_rect = raw_blobs[i].rect;
        double combined_area = raw_blobs[i].area;
        int32_t last_segment_width = combined_rect.width;

        while (const std::optional<size_t> next_j = find_next_stripe_segment(
                   combined_rect,
                   last_segment_width,
                   raw_blobs,
                   consumed,
                   i + 1,
                   config
               )) {
            const cv::Rect& cand = raw_blobs[*next_j].rect;
            const int32_t vertical_gap = std::max(
                0,
                cand.y - (combined_rect.y + combined_rect.height)
            );

            // Estimate unsegmented white stripe area bridged between upper and lower segments:
            // $$ A_{\text{stripe}} = \frac{w_{\text{top}} + w_{\text{bot}}}{2} \max(0, \Delta y) $$
            const double stripe_area =
                0.5 * static_cast<double>(last_segment_width + cand.width) *
                static_cast<double>(vertical_gap);

            combined_rect = combined_rect | cand;
            combined_area += raw_blobs[*next_j].area + stripe_area;
            last_segment_width = cand.width;
            consumed[*next_j] = 1;
        }

        paired_blobs.push_back(ColorBlob{
            .rect = combined_rect,
            .area = combined_area
        });
    }

    return paired_blobs;
}

// Validates a paired blob against geometric cone shape constraints and returns a ConeDetection if valid.
[[nodiscard]] std::optional<ConeDetection> evaluate_blob_as_cone(
    const ColorBlob& blob,
    ConeColor channel_color,
    int32_t active_h,
    float res_scale,
    const ClassicConeDetectorConfig& config
) noexcept {
    const cv::Rect& rect = blob.rect;
    if (rect.width < config.min_width ||
        rect.height < config.min_height ||
        blob.area < config.min_cone_area) {
        return std::nullopt;
    }

    // Enforce upright cone height-to-width aspect ratio:
    // $$ r_{\text{aspect}} = \frac{h}{w} \in [r_{\min}, r_{\max}] $$
    const float aspect = static_cast<float>(rect.height) / static_cast<float>(rect.width);
    if (aspect < config.min_aspect_ratio || aspect > config.max_aspect_ratio) {
        return std::nullopt;
    }

    // Enforce triangular fill ratio within the bounding rectangle:
    // $$ r_{\text{fill}} = \frac{A_{\text{blob}}}{w \cdot h} \in [f_{\min}, f_{\max}] $$
    const float box_area = static_cast<float>(rect.width * rect.height);
    const float fill_ratio = static_cast<float>(blob.area) / box_area;
    if (fill_ratio < config.min_fill_ratio || fill_ratio > config.max_fill_ratio) {
        return std::nullopt;
    }

    // Enforce resolution-scaled perspective height bounds as a linear function of vertical coordinate:
    // $$ y_n = \frac{y + h - y_{\text{horizon}}}{H - y_{\text{horizon}}}, \quad h_{\min}(y_n) = s_{\text{res}}(h_{0,\min} + m_{\min} y_n), \quad h_{\max}(y_n) = s_{\text{res}}(h_{0,\max} + m_{\max} y_n) $$
    const float norm_y = static_cast<float>(
        rect.y + rect.height - config.horizon_y
    ) / static_cast<float>(active_h);
    const float max_expected_h = res_scale * (
        config.max_expected_height_base_px + norm_y * config.max_expected_height_slope_px
    );
    const float min_expected_h = res_scale * (
        config.min_expected_height_base_px + norm_y * config.min_expected_height_slope_px
    );
    const float h_px = static_cast<float>(rect.height);
    if (h_px > max_expected_h || h_px < min_expected_h) {
        return std::nullopt;
    }

    // Distinguish BigOrange gate cones (0.505 m) from small Orange cones (0.325 m) by perspective height.
    ConeColor detected_color = channel_color;
    if (detected_color == ConeColor::Orange) {
        const float big_orange_min_h = res_scale * (
            config.big_orange_height_base_px + norm_y * config.big_orange_height_slope_px
        );
        if (h_px >= big_orange_min_h) {
            detected_color = ConeColor::BigOrange;
        }
    }

    const cv::Point2f base_uv(
        static_cast<float>(rect.x) + 0.5f * static_cast<float>(rect.width),
        static_cast<float>(rect.y + rect.height)
    );

    return ConeDetection{
        .bbox = rect,
        .base_uv = base_uv,
        .color = detected_color,
        .confidence = std::min(config.max_confidence, fill_ratio * config.confidence_fill_scale)
    };
}

} // namespace

ClassicConeDetector::ClassicConeDetector(const ClassicConeDetectorConfig& config)
    : config(config),
      kernel_open(
          cv::getStructuringElement(
              cv::MORPH_ELLIPSE,
              cv::Size(
                  std::max(1, config.morph_open_kernel_size_px),
                  std::max(1, config.morph_open_kernel_size_px)
              )
          )
      ),
      kernel_close(
          cv::getStructuringElement(
              cv::MORPH_RECT,
              cv::Size(
                  std::max(1, config.morph_close_kernel_width_px),
                  std::max(1, config.morph_close_kernel_height_px)
              )
          )
      ) {}

ClassicConeDetector::ClassicConeDetector(
    const RoiConfig& roi_config,
    ClassicConeDetectorConfig config
)
    : ClassicConeDetector([&] {
          config.horizon_y = roi_config.horizon_y;
          return config;
      }()) {}

std::vector<ConeDetection> ClassicConeDetector::detect(const cv::Mat& frame_bgr) {
    if (frame_bgr.empty()) {
        return {};
    }

    // Convert BGR frame to HSV color space for illumination-tolerant segmentation.
    cv::Mat hsv;
    cv::cvtColor(frame_bgr, hsv, cv::COLOR_BGR2HSV);

    // Threshold blue, yellow, and dual-range orange cone hue/saturation/value bands.
    const auto threshold_hsv = [&hsv](const HsvRange& band, cv::Mat& out_mask) {
        cv::inRange(
            hsv,
            cv::Scalar(band.h_min, band.s_min, band.v_min),
            cv::Scalar(band.h_max, band.s_max, band.v_max),
            out_mask
        );
    };

    cv::Mat mask_blue;
    threshold_hsv(this->config.hsv_blue, mask_blue);

    cv::Mat mask_yellow;
    threshold_hsv(this->config.hsv_yellow, mask_yellow);

    cv::Mat mask_orange_low;
    cv::Mat mask_orange_high;
    threshold_hsv(this->config.hsv_orange_low, mask_orange_low);
    threshold_hsv(this->config.hsv_orange_high, mask_orange_high);
    cv::Mat mask_orange = mask_orange_low | mask_orange_high;

    struct ColorChannel {
        cv::Mat mask;
        ConeColor color;
    };
    const std::vector<ColorChannel> channels = {
        {mask_blue, ConeColor::Blue},
        {mask_yellow, ConeColor::Yellow},
        {mask_orange, ConeColor::Orange},
    };

    std::vector<ConeDetection> detections;
    const int32_t active_h = std::max(1, frame_bgr.rows - this->config.horizon_y);
    const float ref_h = std::max(1.0f, this->config.reference_frame_height_px);
    const float res_scale = static_cast<float>(frame_bgr.rows) / ref_h;

    for (const ColorChannel& channel : channels) {
        // Suppress speckle noise with morphological opening, then bridge small vertical gaps.
        cv::Mat opened_mask;
        cv::Mat cleaned_mask;
        cv::morphologyEx(channel.mask, opened_mask, cv::MORPH_OPEN, this->kernel_open);
        cv::morphologyEx(opened_mask, cleaned_mask, cv::MORPH_CLOSE, this->kernel_close);

        // Extract contours and merge vertically split cone segments across stripes.
        const std::vector<ColorBlob> raw_blobs =
            extract_raw_blobs(cleaned_mask, this->config);
        const std::vector<ColorBlob> paired_blobs =
            pair_vertically_split_blobs(raw_blobs, this->config);

        for (const ColorBlob& blob : paired_blobs) {
            if (const std::optional<ConeDetection> det = evaluate_blob_as_cone(
                    blob,
                    channel.color,
                    active_h,
                    res_scale,
                    this->config
                )) {
                detections.push_back(*det);
            }
        }
    }

    return with_assigned_detection_ids(std::move(detections));
}

const char* ClassicConeDetector::name() const noexcept {
    return "Classic CV (HSV + Stripe Pairing)";
}

} // namespace perception

#include "perception/classic_cone_detector.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace perception {

// Represents a contiguous same-color contour region before or after stripe pairing.
struct ColorBlob {
    cv::Rect rect;
    double area{0.0};
    bool merged{false};
};

// Extracts contours from a color mask and merges vertically split top/bottom cone halves.
static std::vector<ColorBlob> extract_and_pair_blobs(
    const cv::Mat& binary_mask,
    int32_t horizon_y,
    double min_blob_area
) {
    // Find external contours in the binary color mask.
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(
        binary_mask,
        contours,
        cv::RETR_EXTERNAL,
        cv::CHAIN_APPROX_SIMPLE
    );

    // Filter out tiny noise contours and regions above the horizon cutoff.
    std::vector<ColorBlob> raw_blobs;
    for (const auto& contour : contours) {
        const double area = cv::contourArea(contour);
        if (area < min_blob_area) {
            continue;
        }
        const cv::Rect rect = cv::boundingRect(contour);
        if (rect.y < horizon_y) {
            continue;
        }
        raw_blobs.push_back(ColorBlob{
            .rect = rect,
            .area = area,
            .merged = false
        });
    }

    // Sort blobs from top to bottom so tips are processed before bases.
    std::ranges::sort(raw_blobs, [](const ColorBlob& a, const ColorBlob& b) {
        return a.rect.y < b.rect.y;
    });

    // Pair vertically aligned top-tip and bottom-base blobs split by the middle stripe.
    std::vector<ColorBlob> paired_blobs;
    paired_blobs.reserve(raw_blobs.size());

    for (size_t i = 0; i < raw_blobs.size(); ++i) {
        if (raw_blobs[i].merged) {
            continue;
        }
        cv::Rect combined_rect = raw_blobs[i].rect;
        double combined_area = raw_blobs[i].area;

        // Search for a wider base blob directly beneath the current tip blob.
        for (size_t j = i + 1; j < raw_blobs.size(); ++j) {
            if (raw_blobs[j].merged) {
                continue;
            }
            const cv::Rect& cand = raw_blobs[j].rect;
            const int32_t top_cx = combined_rect.x + combined_rect.width / 2;
            const int32_t bot_cx = cand.x + cand.width / 2;
            const int32_t vertical_gap = cand.y - (combined_rect.y + combined_rect.height);
            const int32_t max_gap = std::max(
                14,
                static_cast<int32_t>(static_cast<float>(combined_rect.height) * 1.8f)
            );
            const int32_t max_dx = std::max(combined_rect.width, cand.width) / 2 + 4;

            // Merge the two blobs if they align horizontally and the bottom half is wider.
            if (vertical_gap >= -4 &&
                vertical_gap <= max_gap &&
                std::abs(top_cx - bot_cx) <= max_dx &&
                cand.width >= combined_rect.width) {
                combined_rect = combined_rect | cand;
                combined_area += raw_blobs[j].area;
                raw_blobs[j].merged = true;
                break;
            }
        }

        paired_blobs.push_back(ColorBlob{
            .rect = combined_rect,
            .area = combined_area,
            .merged = false
        });
    }

    return paired_blobs;
}

ClassicConeDetector::ClassicConeDetector(const ClassicConeDetectorConfig& config)
    : config(config),
      kernel_open(
          cv::getStructuringElement(
              cv::MORPH_ELLIPSE,
              cv::Size(3, 3)
          )
      ),
      kernel_close(
          cv::getStructuringElement(
              cv::MORPH_RECT,
              cv::Size(5, 11)
          )
      ) {}

std::vector<ConeDetection> ClassicConeDetector::detect(const cv::Mat& frame_bgr) {
    if (frame_bgr.empty()) {
        return {};
    }

    // Convert BGR frame to HSV color space for illumination-tolerant segmentation.
    cv::Mat hsv;
    cv::cvtColor(frame_bgr, hsv, cv::COLOR_BGR2HSV);

    // Threshold blue cone hue/saturation/value range.
    cv::Mat mask_blue;
    cv::inRange(
        hsv,
        cv::Scalar(98, 75, 45),
        cv::Scalar(135, 255, 255),
        mask_blue
    );

    // Threshold yellow cone hue/saturation/value range.
    cv::Mat mask_yellow;
    cv::inRange(
        hsv,
        cv::Scalar(18, 95, 70),
        cv::Scalar(36, 255, 255),
        mask_yellow
    );

    // Threshold orange/red-orange hue wraps around 0 and 180 in OpenCV HSV.
    cv::Mat mask_orange_low;
    cv::Mat mask_orange_high;
    cv::inRange(
        hsv,
        cv::Scalar(2, 150, 100),
        cv::Scalar(15, 255, 255),
        mask_orange_low
    );
    cv::inRange(
        hsv,
        cv::Scalar(170, 150, 100),
        cv::Scalar(179, 255, 255),
        mask_orange_high
    );
    cv::Mat mask_orange = mask_orange_low | mask_orange_high;

    struct ColorChannel {
        cv::Mat mask;
        ConeColor color;
    };
    std::vector<ColorChannel> channels = {
        {mask_blue, ConeColor::Blue},
        {mask_yellow, ConeColor::Yellow},
        {mask_orange, ConeColor::Orange},
    };

    std::vector<ConeDetection> detections;
    const int32_t active_h = std::max(1, frame_bgr.rows - this->config.horizon_y);

    for (auto& channel : channels) {
        // Suppress speckle noise with morphological opening, then bridge small vertical gaps.
        cv::morphologyEx(
            channel.mask,
            channel.mask,
            cv::MORPH_OPEN,
            this->kernel_open
        );
        cv::morphologyEx(
            channel.mask,
            channel.mask,
            cv::MORPH_CLOSE,
            this->kernel_close
        );

        // Extract contours and merge vertically split cone halves across the stripe.
        const std::vector<ColorBlob> blobs = extract_and_pair_blobs(
            channel.mask,
            this->config.horizon_y,
            this->config.min_blob_area
        );

        for (const ColorBlob& blob : blobs) {
            const cv::Rect& rect = blob.rect;
            // Reject blobs smaller than the minimum cone dimensions or area.
            if (rect.width < this->config.min_width ||
                rect.height < this->config.min_height ||
                blob.area < this->config.min_cone_area) {
                continue;
            }

            // Enforce upright cone height-to-width aspect ratio bounds.
            const float aspect =
                static_cast<float>(rect.height) / static_cast<float>(rect.width);
            if (aspect < this->config.min_aspect_ratio ||
                aspect > this->config.max_aspect_ratio) {
                continue;
            }

            // Enforce triangular fill ratio within the bounding rectangle.
            const float box_area = static_cast<float>(rect.width * rect.height);
            const float fill_ratio = static_cast<float>(blob.area) / box_area;
            if (fill_ratio < this->config.min_fill_ratio ||
                fill_ratio > this->config.max_fill_ratio) {
                continue;
            }

            // Reject boxes whose pixel height is inconsistent with their vertical perspective position.
            const float norm_y = static_cast<float>(
                rect.y + rect.height - this->config.horizon_y
            ) / static_cast<float>(active_h);
            const float max_expected_h = 28.0f + norm_y * 250.0f;
            const float min_expected_h = 7.0f + norm_y * 45.0f;
            const float h_px = static_cast<float>(rect.height);
            if (h_px > max_expected_h || h_px < min_expected_h) {
                continue;
            }

            detections.push_back(ConeDetection{
                .bbox = rect,
                .color = channel.color,
                .confidence = std::min(0.99f, fill_ratio * 1.4f)
            });
        }
    }

    return detections;
}

const char* ClassicConeDetector::name() const noexcept {
    return "Classic CV (HSV + Stripe Pairing)";
}

} // namespace perception

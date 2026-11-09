#include "perception/classic_cone_detector.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace perception {

// Represents a contiguous same-color contour region before or after stripe pairing.
struct ColorBlob {
    cv::Rect rect;
    double area{0.0};
    bool merged{false};
};

// Extracts contours from a color mask and iteratively merges vertically split cone segments.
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

    // Iteratively chain vertically aligned segments (supporting 1-stripe small and 2-stripe big cones).
    std::vector<ColorBlob> paired_blobs;
    paired_blobs.reserve(raw_blobs.size());

    for (size_t i = 0; i < raw_blobs.size(); ++i) {
        if (raw_blobs[i].merged) {
            continue;
        }
        cv::Rect combined_rect = raw_blobs[i].rect;
        double combined_area = raw_blobs[i].area;
        int32_t last_segment_width = combined_rect.width;

        // Repeatedly search for the closest wider segment directly beneath the current merged box.
        while (true) {
            size_t best_j = raw_blobs.size();
            int32_t best_dist = std::numeric_limits<int32_t>::max();

            for (size_t j = i + 1; j < raw_blobs.size(); ++j) {
                if (raw_blobs[j].merged) {
                    continue;
                }
                const cv::Rect& cand = raw_blobs[j].rect;
                const int32_t top_cx = combined_rect.x + combined_rect.width / 2;
                const int32_t bot_cx = cand.x + cand.width / 2;
                const int32_t dx = std::abs(top_cx - bot_cx);
                const int32_t vertical_gap = cand.y - (combined_rect.y + combined_rect.height);
                const int32_t max_gap = std::max(
                    14,
                    static_cast<int32_t>(static_cast<float>(combined_rect.height) * 1.8f)
                );
                const int32_t max_dx = std::max(combined_rect.width, cand.width) / 2 + 4;

                if (vertical_gap >= -4 &&
                    vertical_gap <= max_gap &&
                    dx <= max_dx &&
                    cand.width >= last_segment_width) {
                    const int32_t dist = std::max(0, vertical_gap) + dx;
                    if (dist < best_dist) {
                        best_dist = dist;
                        best_j = j;
                    }
                }
            }

            if (best_j == raw_blobs.size()) {
                break;
            }

            const cv::Rect& cand = raw_blobs[best_j].rect;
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
            combined_area += raw_blobs[best_j].area + stripe_area;
            last_segment_width = cand.width;
            raw_blobs[best_j].merged = true;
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
    const float res_scale = static_cast<float>(frame_bgr.rows) / 1080.0f;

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

        // Extract contours and merge vertically split cone segments across stripes.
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

            // Enforce upright cone height-to-width aspect ratio:
            // $$ r_{\text{aspect}} = \frac{h}{w} \in [r_{\min}, r_{\max}] $$
            const float aspect =
                static_cast<float>(rect.height) / static_cast<float>(rect.width);
            if (aspect < this->config.min_aspect_ratio ||
                aspect > this->config.max_aspect_ratio) {
                continue;
            }

            // Enforce triangular fill ratio within the bounding rectangle:
            // $$ r_{\text{fill}} = \frac{A_{\text{blob}}}{w \cdot h} \in [f_{\min}, f_{\max}] $$
            const float box_area = static_cast<float>(rect.width * rect.height);
            const float fill_ratio = static_cast<float>(blob.area) / box_area;
            if (fill_ratio < this->config.min_fill_ratio ||
                fill_ratio > this->config.max_fill_ratio) {
                continue;
            }

            // Enforce resolution-scaled perspective height bounds as a linear function of vertical coordinate:
            // $$ y_n = \frac{y + h - y_{\text{horizon}}}{H - y_{\text{horizon}}}, \quad h_{\min}(y_n) = s_{\text{res}}(7 + 45 y_n), \quad h_{\max}(y_n) = s_{\text{res}}(28 + 250 y_n) $$
            const float norm_y = static_cast<float>(
                rect.y + rect.height - this->config.horizon_y
            ) / static_cast<float>(active_h);
            const float max_expected_h = res_scale * (28.0f + norm_y * 250.0f);
            const float min_expected_h = res_scale * (7.0f + norm_y * 45.0f);
            const float h_px = static_cast<float>(rect.height);
            if (h_px > max_expected_h || h_px < min_expected_h) {
                continue;
            }

            // Distinguish BigOrange gate cones (0.505 m) from small Orange cones (0.325 m) by perspective height.
            ConeColor detected_color = channel.color;
            if (detected_color == ConeColor::Orange) {
                const float big_orange_min_h = res_scale * (16.0f + norm_y * 135.0f);
                if (h_px >= big_orange_min_h) {
                    detected_color = ConeColor::BigOrange;
                }
            }

            const cv::Point2f base_uv(
                static_cast<float>(rect.x) + 0.5f * static_cast<float>(rect.width),
                static_cast<float>(rect.y + rect.height)
            );

            detections.push_back(ConeDetection{
                .bbox = rect,
                .base_uv = base_uv,
                .color = detected_color,
                .confidence = std::min(0.99f, fill_ratio * 1.4f)
            });
        }
    }

    assign_detection_ids(detections);
    return detections;
}

const char* ClassicConeDetector::name() const noexcept {
    return "Classic CV (HSV + Stripe Pairing)";
}

} // namespace perception

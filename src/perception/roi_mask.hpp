#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <yaml-cpp/yaml.h>

namespace perception {

// Region-of-interest mask parameters in image pixel coordinates.
struct RoiConfig {
    int32_t width{0};
    int32_t height{0};
    int32_t horizon_y{0};
    std::vector<cv::Point> ego_polygon{};
};

// Loads ROI mask configuration from a parsed YAML root node.
[[nodiscard]] RoiConfig load_roi_config(const YAML::Node& root);

// Loads ROI mask configuration from a YAML file path.
[[nodiscard]] RoiConfig load_roi_config(const std::string& yaml_path);

// Precomputed binary mask zeroing the skybox ($v < v_{\text{horizon}}$) and ego-vehicle polygon.
class RoiMask {
public:
    RoiMask() = default;
    explicit RoiMask(const RoiConfig& config);

    // Applies the binary ROI mask to frame, resizing the mask if frame dimensions differ.
    [[nodiscard]] cv::Mat apply(const cv::Mat& frame) const;
    [[nodiscard]] const cv::Mat& mask() const noexcept;

    [[nodiscard]] bool empty() const noexcept {
        return this->binary_mask.empty();
    }

    [[nodiscard]] int32_t width() const noexcept {
        return this->binary_mask.cols;
    }

    [[nodiscard]] int32_t height() const noexcept {
        return this->binary_mask.rows;
    }

    // Returns true when pixel $(u, v)$ and its $\pm\text{border\_margin\_px}$ cardinal neighborhood
    // lie strictly inside the active (unmasked) ROI. When frame_width/frame_height are positive and
    // differ from the mask resolution, scales pixel coordinates consistently with apply().
    [[nodiscard]] bool is_pixel_unmasked(
        double u_px,
        double v_px,
        int32_t border_margin_px = 0,
        int32_t frame_width = 0,
        int32_t frame_height = 0
    ) const noexcept;

private:
    cv::Mat binary_mask{};
};

} // namespace perception

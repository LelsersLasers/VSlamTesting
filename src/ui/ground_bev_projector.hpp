#pragma once

#include <cstdint>
#include <optional>

#include <opencv2/core.hpp>

#include "camera/camera_calibration.hpp"
#include "geometry/camera_transform.hpp"
#include "ui/ui_config.hpp"
#include "utils/quantities.hpp"

namespace ui {

// Projects a calibrated camera frame onto the ISO 8855 vehicle ground plane ($Z_v = 0$) over the
// LocalMapUiConfig metric rectangle, applying a static binary ROI mask so masked-out pixels (skybox
// and ego chassis polygon) and out-of-FOV pixels become transparent in the resulting BGRA image.
class GroundBevProjector {
public:
    GroundBevProjector(
        const camera::CameraCalibration& calibration,
        const LocalMapUiConfig& local_map_config,
        const cv::Mat& roi_binary_mask = {},
        int32_t max_output_dim_px = 512
    );

    // Warps a 3-channel BGR camera frame into a cached 4-channel BGRA bird's-eye view image.
    // Returns an empty cv::Mat when metric calibration is unavailable or frame_bgr is invalid.
    [[nodiscard]] const cv::Mat& project_to_bgra(const cv::Mat& frame_bgr);

    [[nodiscard]] cv::Size output_size() const noexcept {
        return this->output_size_;
    }

    // Maps a BEV pixel center (bx + 0.5, by + 0.5) to its ISO 8855 vehicle ground coordinate (X_v, Y_v).
    [[nodiscard]] utils::Position2d pixel_to_ground(
        int32_t bx,
        int32_t by
    ) const noexcept;

    // Projects a vehicle-frame ground point (X_v, Y_v, 0) into camera pixel coordinates (u, v).
    [[nodiscard]] std::optional<camera::PixelPoint> ground_to_camera_pixel(
        const utils::Position2d& ground_pos
    ) const noexcept;

private:
    void ensure_lut_for_frame(cv::Size frame_size);

    camera::CameraCalibration calibration_{};
    geometry::CameraToVehicleTransform cam_to_veh_{};
    LocalMapUiConfig local_map_config_{};
    cv::Mat roi_binary_mask_{};
    cv::Size output_size_{0, 0};

    cv::Size cached_frame_size_{0, 0};
    cv::Mat map1_{};
    cv::Mat map2_{};
    cv::Mat valid_alpha_{};
    cv::Mat bev_bgr_{};
    cv::Mat bev_bgra_{};
};

} // namespace ui

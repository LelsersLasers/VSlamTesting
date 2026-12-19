#include "ui/ground_bev_projector.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <opencv2/imgproc.hpp>

namespace ui {

namespace {

inline constexpr double MIN_CAMERA_DEPTH_M = 0.15;

[[nodiscard]] cv::Size compute_bev_output_size(
    const LocalMapUiConfig& cfg,
    int32_t max_dim_px
) noexcept {
    const double span_x_m = std::max(1.0e-3, utils::siValue(cfg.max_x - cfg.min_x));
    const double span_y_m = std::max(1.0e-3, utils::siValue(2.0 * cfg.half_y));
    const int32_t clamped_max = std::max<int32_t>(32, max_dim_px);

    if (span_y_m >= span_x_m) {
        const int32_t h = std::max<int32_t>(
            16,
            static_cast<int32_t>(std::lround(static_cast<double>(clamped_max) * (span_x_m / span_y_m)))
        );
        return cv::Size(clamped_max, h);
    }

    const int32_t w = std::max<int32_t>(
        16,
        static_cast<int32_t>(std::lround(static_cast<double>(clamped_max) * (span_y_m / span_x_m)))
    );
    return cv::Size(w, clamped_max);
}

} // namespace

GroundBevProjector::GroundBevProjector(
    const camera::CameraCalibration& calibration,
    const LocalMapUiConfig& local_map_config,
    const cv::Mat& roi_binary_mask,
    int32_t max_output_dim_px
)
    : calibration_(calibration),
      cam_to_veh_(calibration.camera_to_vehicle_transform()),
      local_map_config_(local_map_config),
      roi_binary_mask_(roi_binary_mask.empty() ? cv::Mat{} : roi_binary_mask.clone()),
      output_size_(compute_bev_output_size(local_map_config, max_output_dim_px)) {}

utils::Position2d GroundBevProjector::pixel_to_ground(
    int32_t bx,
    int32_t by
) const noexcept {
    const double max_x_m = utils::siValue(this->local_map_config_.max_x);
    const double min_x_m = utils::siValue(this->local_map_config_.min_x);
    const double half_y_m = utils::siValue(this->local_map_config_.half_y);
    const double span_x_m = max_x_m - min_x_m;
    const double span_y_m = 2.0 * half_y_m;

    const double u_norm =
        (static_cast<double>(bx) + 0.5) / static_cast<double>(this->output_size_.width);
    const double v_norm =
        (static_cast<double>(by) + 0.5) / static_cast<double>(this->output_size_.height);

    const double x_m = max_x_m - v_norm * span_x_m;
    const double y_m = half_y_m - u_norm * span_y_m;
    return utils::pos2d(x_m, y_m);
}

std::optional<camera::PixelPoint> GroundBevProjector::ground_to_camera_pixel(
    const utils::Position2d& ground_pos
) const noexcept {
    if (!this->calibration_.has_observable_metric_scale()) {
        return std::nullopt;
    }

    const utils::Position3d pt_veh = utils::pos3d(
        utils::siValue(utils::x(ground_pos)),
        utils::siValue(utils::y(ground_pos)),
        0.0
    );
    const Eigen::Vector3d pt_cam =
        utils::siValue(this->cam_to_veh_.vehicle_to_camera_point(pt_veh));
    if (pt_cam.z() <= MIN_CAMERA_DEPTH_M) {
        return std::nullopt;
    }

    const double u_px =
        this->calibration_.fx_px * (pt_cam.x() / pt_cam.z()) + this->calibration_.cx_px;
    const double v_px =
        this->calibration_.fy_px * (pt_cam.y() / pt_cam.z()) + this->calibration_.cy_px;
    if (!std::isfinite(u_px) || !std::isfinite(v_px)) {
        return std::nullopt;
    }

    return camera::PixelPoint{
        .x = static_cast<float>(u_px),
        .y = static_cast<float>(v_px)
    };
}

void GroundBevProjector::ensure_lut_for_frame(cv::Size frame_size) {
    if (frame_size == this->cached_frame_size_ && !this->map1_.empty()) {
        return;
    }

    this->cached_frame_size_ = frame_size;

    cv::Mat effective_mask;
    if (!this->roi_binary_mask_.empty()) {
        if (this->roi_binary_mask_.size() == frame_size) {
            effective_mask = this->roi_binary_mask_;
        } else {
            cv::resize(
                this->roi_binary_mask_,
                effective_mask,
                frame_size,
                0.0,
                0.0,
                cv::INTER_NEAREST
            );
        }
    }

    cv::Mat map_x(this->output_size_, CV_32FC1, cv::Scalar(-1.0f));
    cv::Mat map_y(this->output_size_, CV_32FC1, cv::Scalar(-1.0f));
    this->valid_alpha_.create(this->output_size_, CV_8UC1);
    this->valid_alpha_.setTo(cv::Scalar(0));

    const float max_u = static_cast<float>(frame_size.width - 1);
    const float max_v = static_cast<float>(frame_size.height - 1);

    for (int32_t by = 0; by < this->output_size_.height; ++by) {
        auto* mx_row = map_x.ptr<float>(by);
        auto* my_row = map_y.ptr<float>(by);
        auto* alpha_row = this->valid_alpha_.ptr<uint8_t>(by);

        for (int32_t bx = 0; bx < this->output_size_.width; ++bx) {
            const std::optional<camera::PixelPoint> px =
                this->ground_to_camera_pixel(this->pixel_to_ground(bx, by));
            if (!px.has_value()) {
                continue;
            }
            if (px->x < 0.0f || px->x > max_u || px->y < 0.0f || px->y > max_v) {
                continue;
            }

            if (!effective_mask.empty()) {
                const int32_t ui = std::clamp(
                    static_cast<int32_t>(std::lround(px->x)),
                    int32_t{0},
                    frame_size.width - 1
                );
                const int32_t vi = std::clamp(
                    static_cast<int32_t>(std::lround(px->y)),
                    int32_t{0},
                    frame_size.height - 1
                );
                if (effective_mask.at<uint8_t>(vi, ui) == 0) {
                    continue;
                }
            }

            mx_row[bx] = px->x;
            my_row[bx] = px->y;
            alpha_row[bx] = 255;
        }
    }

    cv::convertMaps(map_x, map_y, this->map1_, this->map2_, CV_16SC2);
}

const cv::Mat& GroundBevProjector::project_to_bgra(const cv::Mat& frame_bgr) {
    if (!this->calibration_.has_observable_metric_scale() ||
        frame_bgr.empty() ||
        frame_bgr.type() != CV_8UC3) {
        this->bev_bgra_.release();
        return this->bev_bgra_;
    }

    this->ensure_lut_for_frame(frame_bgr.size());

    cv::remap(
        frame_bgr,
        this->bev_bgr_,
        this->map1_,
        this->map2_,
        cv::INTER_LINEAR,
        cv::BORDER_CONSTANT,
        cv::Scalar(0, 0, 0)
    );

    this->bev_bgra_.create(this->output_size_, CV_8UC4);
    for (int32_t by = 0; by < this->output_size_.height; ++by) {
        const auto* src_row = this->bev_bgr_.ptr<cv::Vec3b>(by);
        const auto* alpha_row = this->valid_alpha_.ptr<uint8_t>(by);
        auto* dst_row = this->bev_bgra_.ptr<cv::Vec4b>(by);

        for (int32_t bx = 0; bx < this->output_size_.width; ++bx) {
            const uint8_t a = alpha_row[bx];
            if (a == 0) {
                dst_row[bx] = cv::Vec4b(0, 0, 0, 0);
            } else {
                const cv::Vec3b& bgr = src_row[bx];
                dst_row[bx] = cv::Vec4b(bgr[0], bgr[1], bgr[2], a);
            }
        }
    }

    return this->bev_bgra_;
}

} // namespace ui

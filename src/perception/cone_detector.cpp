#include "perception/cone_detector.hpp"

namespace perception {

cv::Scalar cone_color_to_bgr(ConeColor color) noexcept {
    const RgbColor rgb = cone_color_to_rgb(color);
    return cv::Scalar(rgb.b, rgb.g, rgb.r);
}

} // namespace perception

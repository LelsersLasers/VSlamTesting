#include "perception/cone_detector.hpp"

namespace perception {

cv::Scalar cone_color_to_bgr(ConeColor color) noexcept {
    const RgbColor rgb = cone_color_to_rgb(color);
    return cv::Scalar(rgb.b, rgb.g, rgb.r);
}

const char* cone_color_to_label(ConeColor color) noexcept {
    switch (color) {
        case ConeColor::Blue:
            return "Blue";
        case ConeColor::Yellow:
            return "Yellow";
        case ConeColor::Orange:
            return "Orange";
        case ConeColor::BigOrange:
            return "BigOrange";
        case ConeColor::Unknown:
            return "Unknown";
    }
    return "Unknown";
}

} // namespace perception

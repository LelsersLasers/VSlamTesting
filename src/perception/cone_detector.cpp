#include "perception/cone_detector.hpp"

#include <algorithm>
#include <iterator>
#include <utility>

namespace perception {

ColorEstimate accumulate_color_evidence(
    ColorEvidence evidence,
    ConeColor current_color,
    ConeColor obs_color,
    double weight
) noexcept {
    const auto idx = static_cast<size_t>(std::to_underlying(obs_color));
    if (idx < evidence.size() && weight > 0.0) {
        evidence[idx] += weight;
    }

    const auto best_it = std::ranges::max_element(evidence);
    const ConeColor resolved_color = (*best_it > 0.0)
        ? static_cast<ConeColor>(std::distance(evidence.begin(), best_it))
        : current_color;

    return ColorEstimate{
        .evidence = evidence,
        .dominant_color = resolved_color
    };
}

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

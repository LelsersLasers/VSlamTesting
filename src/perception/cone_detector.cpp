#include "perception/cone_detector.hpp"

#include <algorithm>
#include <iterator>
#include <utility>

namespace perception {

namespace {

[[nodiscard]] ColorEstimate resolve_color_estimate(
    const ColorEvidence& evidence,
    ConeColor fallback_color
) noexcept {
    const auto best_it = std::ranges::max_element(evidence);
    const ConeColor resolved_color = (*best_it > 0.0)
        ? static_cast<ConeColor>(std::distance(evidence.begin(), best_it))
        : fallback_color;

    return ColorEstimate{
        .evidence = evidence,
        .dominant_color = resolved_color
    };
}

} // namespace

std::optional<double> compute_color_match_penalty(
    ConeColor reference_color,
    bool reference_is_confirmed,
    ConeColor obs_color,
    float obs_confidence,
    const ColorMatchConfig& config
) noexcept {
    if (reference_color == ConeColor::Unknown || obs_color == ConeColor::Unknown) {
        return config.unknown_color_penalty;
    }
    if (reference_color == obs_color) {
        return 0.0;
    }
    // Small orange and big orange gate cones share hue and can toggle near the height boundary.
    if (is_orange_family(reference_color) && is_orange_family(obs_color)) {
        return config.orange_variant_penalty;
    }
    // Disallow conflicting colors (e.g. Blue vs Yellow) when either reference or detection is confident.
    if (reference_is_confirmed || obs_confidence >= config.confident_color_threshold) {
        return std::nullopt;
    }
    return config.low_confidence_color_mismatch_penalty;
}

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
    return resolve_color_estimate(evidence, current_color);
}

ColorEstimate merge_color_evidence(
    const ColorEvidence& lhs,
    const ColorEvidence& rhs,
    ConeColor fallback_color
) noexcept {
    ColorEvidence merged{};
    for (size_t i = 0; i < merged.size(); ++i) {
        merged[i] = lhs[i] + rhs[i];
    }
    return resolve_color_estimate(merged, fallback_color);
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

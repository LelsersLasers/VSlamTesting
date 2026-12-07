#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include <opencv2/core.hpp>

#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace perception {

// Formula Student cone color classes.
enum class ConeColor : uint8_t {
    Blue = 0,
    Yellow = 1,
    Orange = 2,
    BigOrange = 3,
    Unknown = 4
};

// Standard Formula Student (FSG/FSS) physical cone heights and base radii.
// Small cones (Blue, Yellow, Orange): 0.325 m height, 0.228 m width -> 0.114 m radius.
// Big orange gate cones (BigOrange):  0.505 m height, 0.285 m width -> 0.1425 m radius.
inline constexpr utils::Length SMALL_CONE_HEIGHT = utils::length(0.325);
inline constexpr utils::Length SMALL_CONE_BASE_RADIUS = utils::length(0.114);
inline constexpr utils::Length BIG_ORANGE_CONE_HEIGHT = utils::length(0.505);
inline constexpr utils::Length BIG_ORANGE_CONE_BASE_RADIUS = utils::length(0.1425);

// Configurable physical cone dimensions (defaulting to FSG/FSS standard dimensions).
struct ConeGeometryConfig {
    utils::Length small_height{SMALL_CONE_HEIGHT};
    utils::Length small_base_radius{SMALL_CONE_BASE_RADIUS};
    utils::Length big_orange_height{BIG_ORANGE_CONE_HEIGHT};
    utils::Length big_orange_base_radius{BIG_ORANGE_CONE_BASE_RADIUS};

    [[nodiscard]] constexpr utils::Length height_for(ConeColor color) const noexcept {
        return (color == ConeColor::BigOrange)
            ? this->big_orange_height
            : this->small_height;
    }

    [[nodiscard]] constexpr utils::Length base_radius_for(ConeColor color) const noexcept {
        return (color == ConeColor::BigOrange)
            ? this->big_orange_base_radius
            : this->small_base_radius;
    }
};

// Returns the physical height of a cone class (0.505 m for BigOrange, 0.325 m otherwise).
[[nodiscard]] constexpr utils::Length cone_height(ConeColor color) noexcept {
    return (color == ConeColor::BigOrange)
        ? BIG_ORANGE_CONE_HEIGHT
        : SMALL_CONE_HEIGHT;
}

// Returns the physical base radius of a cone class (0.1425 m for BigOrange, 0.114 m otherwise).
[[nodiscard]] constexpr utils::Length cone_base_radius(ConeColor color) noexcept {
    return (color == ConeColor::BigOrange)
        ? BIG_ORANGE_CONE_BASE_RADIUS
        : SMALL_CONE_BASE_RADIUS;
}

// Accumulated confidence-weighted evidence across the 4 known cone color classes (Blue, Yellow, Orange, BigOrange).
using ColorEvidence = std::array<double, 4>;

// Updated color evidence histogram and resolved dominant ConeColor.
struct ColorEstimate {
    ColorEvidence evidence{0.0, 0.0, 0.0, 0.0};
    ConeColor dominant_color{ConeColor::Unknown};
};

// Returns true if color is either Orange or BigOrange.
[[nodiscard]] constexpr bool is_orange_family(ConeColor color) noexcept {
    return color == ConeColor::Orange || color == ConeColor::BigOrange;
}

// Returns true if two cone colors are compatible for data association, deduplication, or constellation matching.
[[nodiscard]] constexpr bool are_cone_colors_compatible(
    ConeColor a,
    ConeColor b
) noexcept {
    if (a == ConeColor::Unknown || b == ConeColor::Unknown || a == b) {
        return true;
    }
    return is_orange_family(a) && is_orange_family(b);
}

// Tunable penalties and thresholds for cone color compatibility in data association.
struct ColorMatchConfig {
    double unknown_color_penalty{0.35};
    double orange_variant_penalty{0.20};
    double low_confidence_color_mismatch_penalty{2.0};
    float confident_color_threshold{0.50f};
    double min_color_evidence_weight{0.10};
};

// Computes additive cost penalty for color compatibility between a reference track/landmark and an observation,
// or std::nullopt when colors conflict with high confidence.
[[nodiscard]] std::optional<double> compute_color_match_penalty(
    ConeColor reference_color,
    bool reference_is_confirmed,
    ConeColor obs_color,
    float obs_confidence,
    const ColorMatchConfig& config = {}
) noexcept;

// Accumulates confidence-weighted color evidence and resolves the dominant ConeColor.
[[nodiscard]] ColorEstimate accumulate_color_evidence(
    ColorEvidence evidence,
    ConeColor current_color,
    ConeColor obs_color,
    double weight
) noexcept;

// Sums two ColorEvidence histograms and resolves the dominant ConeColor.
[[nodiscard]] ColorEstimate merge_color_evidence(
    const ColorEvidence& lhs,
    const ColorEvidence& rhs,
    ConeColor fallback_color = ConeColor::Unknown
) noexcept;

// 8-bit RGB color triplet shared by OpenCV and ImGui rendering.
struct RgbColor {
    uint8_t r{200};
    uint8_t g{200};
    uint8_t b{200};
};

// Single 2D cone bounding-box detection in image coordinates.
struct ConeDetection {
    utils::DetectionId id{};
    cv::Rect bbox{};
    std::optional<cv::Point2f> base_uv{};
    ConeColor color{ConeColor::Unknown};
    float confidence{0.0f};

    // Returns the bottom-center pixel $\mathbf{p}_b = (u_b, v_b)$ for ground-plane projection.
    [[nodiscard]] cv::Point2f base_center() const noexcept {
        if (this->base_uv.has_value()) {
            return *this->base_uv;
        }
        // $$ u_b = x + \frac{w}{2}, \quad v_b = y + h $$
        return cv::Point2f(
            static_cast<float>(this->bbox.x) + 0.5f * static_cast<float>(this->bbox.width),
            static_cast<float>(this->bbox.y + this->bbox.height)
        );
    }
};

// Returns detections with sequential 1-based DetectionIds assigned.
[[nodiscard]] inline std::vector<ConeDetection> with_assigned_detection_ids(
    std::vector<ConeDetection> detections
) noexcept {
    for (size_t i = 0; i < detections.size(); ++i) {
        detections[i].id = utils::DetectionId{static_cast<uint64_t>(i + 1)};
    }
    return detections;
}

// Shared interface implemented by all 2D cone detection backends.
class IConeDetector {
public:
    virtual ~IConeDetector() = default;

    // Runs cone detection on a BGR frame and returns detected 2D bounding boxes.
    [[nodiscard]] virtual std::vector<ConeDetection> detect(const cv::Mat& frame_bgr) = 0;

    // Returns the display name of the detector implementation.
    [[nodiscard]] virtual const char* name() const noexcept = 0;
};

// Maps a ConeColor enum value to its canonical RGB visualization color.
[[nodiscard]] constexpr RgbColor cone_color_to_rgb(ConeColor color) noexcept {
    switch (color) {
        case ConeColor::Blue:
            return RgbColor{20, 110, 255};
        case ConeColor::Yellow:
            return RgbColor{255, 230, 0};
        case ConeColor::Orange:
            return RgbColor{255, 140, 0};
        case ConeColor::BigOrange:
            return RgbColor{255, 65, 0};
        case ConeColor::Unknown:
            return RgbColor{200, 200, 200};
    }
    return RgbColor{200, 200, 200};
}

// Maps a ConeColor enum value to its corresponding OpenCV BGR scalar.
[[nodiscard]] cv::Scalar cone_color_to_bgr(ConeColor color) noexcept;

// Maps a ConeColor enum value to a short human-readable string label.
[[nodiscard]] const char* cone_color_to_label(ConeColor color) noexcept;

} // namespace perception

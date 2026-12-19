#pragma once

#include <array>
#include <cstdint>
#include <optional>

#include <Eigen/Core>
#include <imgui.h>

#include "geometry/frames.hpp"
#include "utils/cone_types.hpp"
#include "utils/quantities.hpp"

namespace ui {

inline constexpr int32_t DEFAULT_ELLIPSE_SEGMENTS = 32;
inline constexpr utils::Speed DEFAULT_MAX_COLOR_SPEED = utils::speed(15.0);

// Uniform scale and screen-space origin mapping 2D ISO 8855 coordinates to ImGui screen pixels.
// Default (x_right_y_up = false): $+X$ up, $+Y$ left.
// Landscape (x_right_y_up = true): $+X$ right, $+Y$ up (90 deg CW right-handed rotation).
struct MapViewport {
    ImVec2 origin_px{0.0f, 0.0f};
    float px_per_m{1.0f};
    bool x_right_y_up{false};

    // Maps a 2D ISO 8855 position $(X, Y)$ to ImGui screen coordinates.
    [[nodiscard]] ImVec2 to_screen(const utils::Position2d& pos) const noexcept;

    // Inverse-maps an ImGui screen coordinate back to 2D ISO 8855 world/vehicle coordinates $(X, Y)$.
    [[nodiscard]] utils::Position2d to_world(ImVec2 screen_px) const noexcept;
};

// Converts a ConeColor enum value to a packed ImGui RGBA color using the shared RGB palette.
[[nodiscard]] ImU32 cone_color_to_imgui(
    utils::ConeColor color,
    uint8_t alpha = 255
) noexcept;

// Maps an estimated speed $v \in [0, v_{\max}]$ to a smooth RGB color ramp (Blue -> Cyan/Teal -> Warm Amber/Orange).
[[nodiscard]] ImU32 speed_to_color(
    utils::Speed speed,
    uint8_t alpha = 255,
    utils::Speed max_speed = DEFAULT_MAX_COLOR_SPEED
) noexcept;

// Samples a $k_\sigma$ 2D covariance ellipse boundary in ISO 8855 coordinates ($Z = 0$):
// $$ \mathbf{e}(\alpha) = \boldsymbol{\mu} + k_\sigma \left(\sqrt{\lambda_0}\cos\alpha\,\mathbf{v}_0 + \sqrt{\lambda_1}\sin\alpha\,\mathbf{v}_1\right), \quad \alpha \in [0, 2\pi) $$
[[nodiscard]] std::optional<std::array<utils::Position2d, DEFAULT_ELLIPSE_SEGMENTS>>
sample_covariance_ellipse_points(
    const utils::Position2d& center_pos,
    const Eigen::Matrix2d& cov_m2,
    double sigma_scale
) noexcept;

// Draws a $k_\sigma$ 2D covariance ellipse centered at center_pos in ISO 8855 coordinates.
void draw_covariance_ellipse(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const utils::Position2d& center_pos,
    const Eigen::Matrix2d& cov_m2,
    double sigma_scale,
    ImU32 fill_col,
    ImU32 stroke_col,
    float stroke_width = 1.3f
);

// Draws the 5-vertex ego vehicle chassis icon oriented at pose in ISO 8855 coordinates.
void draw_vehicle_marker(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const geometry::Pose2d& pose = geometry::Pose2d::identity()
);

// Places an ImGui::Checkbox on the current line if it fits inside the panel width, otherwise wraps to a new line.
bool draw_wrapping_checkbox(
    const char* label,
    bool* value,
    float spacing = 8.0f
);

} // namespace ui

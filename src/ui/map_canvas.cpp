#include "ui/map_canvas.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>

#include <Eigen/Eigenvalues>

namespace ui {

ImVec2 MapViewport::to_screen(const utils::Position2d& pos) const noexcept {
    const double x_m = utils::siValue(utils::x(pos));
    const double y_m = utils::siValue(utils::y(pos));
    if (this->x_right_y_up) {
        return ImVec2(
            this->origin_px.x + static_cast<float>(x_m) * this->px_per_m,
            this->origin_px.y - static_cast<float>(y_m) * this->px_per_m
        );
    }
    return ImVec2(
        this->origin_px.x - static_cast<float>(y_m) * this->px_per_m,
        this->origin_px.y - static_cast<float>(x_m) * this->px_per_m
    );
}

utils::Position2d MapViewport::to_world(ImVec2 screen_px) const noexcept {
    const double inv_scale = 1.0 / std::max(1.0e-6, static_cast<double>(this->px_per_m));
    const double du = static_cast<double>(screen_px.x - this->origin_px.x);
    const double dv = static_cast<double>(screen_px.y - this->origin_px.y);
    if (this->x_right_y_up) {
        return utils::pos2d(du * inv_scale, -dv * inv_scale);
    }
    return utils::pos2d(-dv * inv_scale, -du * inv_scale);
}

ImU32 cone_color_to_imgui(
    utils::ConeColor color,
    uint8_t alpha
) noexcept {
    const utils::RgbColor rgb = utils::cone_color_to_rgb(color);
    return IM_COL32(rgb.r, rgb.g, rgb.b, alpha);
}

ImU32 speed_to_color(
    utils::Speed speed,
    uint8_t alpha,
    utils::Speed max_speed
) noexcept {
    const double max_v = std::max(1.0e-3, utils::siValue(max_speed));
    const double norm_v = std::clamp(std::abs(utils::siValue(speed)) / max_v, 0.0, 1.0);

    double r = 0.0;
    double g = 0.0;
    double b = 0.0;
    if (norm_v < 0.5) {
        const double t = norm_v * 2.0;
        r = (1.0 - t) * 35.0  + t * 0.0;
        g = (1.0 - t) * 115.0 + t * 215.0;
        b = (1.0 - t) * 255.0 + t * 185.0;
    } else {
        const double t = (norm_v - 0.5) * 2.0;
        r = (1.0 - t) * 0.0   + t * 255.0;
        g = (1.0 - t) * 215.0 + t * 155.0;
        b = (1.0 - t) * 185.0 + t * 30.0;
    }

    return IM_COL32(
        static_cast<uint8_t>(std::lround(r)),
        static_cast<uint8_t>(std::lround(g)),
        static_cast<uint8_t>(std::lround(b)),
        alpha
    );
}

std::optional<std::array<utils::Position2d, DEFAULT_ELLIPSE_SEGMENTS>>
sample_covariance_ellipse_points(
    const utils::Position2d& center_pos,
    const Eigen::Matrix2d& cov_m2,
    double sigma_scale
) noexcept {
    if (!cov_m2.allFinite() || !std::isfinite(sigma_scale) || sigma_scale < 0.0) {
        return std::nullopt;
    }
    const Eigen::Matrix2d sym_cov = 0.5 * (cov_m2 + cov_m2.transpose());
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> solver(sym_cov);
    if (solver.info() != Eigen::Success) {
        return std::nullopt;
    }

    const Eigen::Vector2d evals = solver.eigenvalues();
    const Eigen::Matrix2d evecs = solver.eigenvectors();
    const double sigma_0_m = sigma_scale * std::sqrt(std::max(0.0, evals(0)));
    const double sigma_1_m = sigma_scale * std::sqrt(std::max(0.0, evals(1)));
    const Eigen::Vector2d axis_0_m = sigma_0_m * evecs.col(0);
    const Eigen::Vector2d axis_1_m = sigma_1_m * evecs.col(1);
    const Eigen::Vector2d center_m = utils::siValue(center_pos);

    std::array<utils::Position2d, DEFAULT_ELLIPSE_SEGMENTS> world_pts{};
    for (int32_t i = 0; i < DEFAULT_ELLIPSE_SEGMENTS; ++i) {
        const double angle_rad =
            (2.0 * std::numbers::pi * static_cast<double>(i)) /
            static_cast<double>(DEFAULT_ELLIPSE_SEGMENTS);
        const Eigen::Vector2d pt_m =
            center_m + std::cos(angle_rad) * axis_0_m + std::sin(angle_rad) * axis_1_m;
        world_pts[static_cast<size_t>(i)] = utils::pos2d(pt_m);
    }
    return world_pts;
}

void draw_covariance_ellipse(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const utils::Position2d& center_pos,
    const Eigen::Matrix2d& cov_m2,
    double sigma_scale,
    ImU32 fill_col,
    ImU32 stroke_col,
    float stroke_width
) {
    const auto world_pts = sample_covariance_ellipse_points(
        center_pos,
        cov_m2,
        sigma_scale
    );
    if (!world_pts.has_value()) {
        return;
    }

    std::array<ImVec2, DEFAULT_ELLIPSE_SEGMENTS> pts{};
    for (size_t i = 0; i < world_pts->size(); ++i) {
        pts[i] = viewport.to_screen((*world_pts)[i]);
    }

    // ImGui::AddConvexPolyFilled requires clockwise screen-space winding (positive signed area in Y-down screen coordinates)
    // so anti-aliased fringe normals point outward.
    float signed_area2 = 0.0f;
    for (size_t i = 0; i < pts.size(); ++i) {
        const ImVec2& p0 = pts[i];
        const ImVec2& p1 = pts[(i + 1) % pts.size()];
        signed_area2 += (p0.x * p1.y - p1.x * p0.y);
    }
    if (signed_area2 < 0.0f) {
        std::ranges::reverse(pts);
    }

    draw_list->AddConvexPolyFilled(
        pts.data(),
        DEFAULT_ELLIPSE_SEGMENTS,
        fill_col
    );
    draw_list->AddPolyline(
        pts.data(),
        DEFAULT_ELLIPSE_SEGMENTS,
        stroke_col,
        ImDrawFlags_Closed,
        stroke_width
    );
}

void draw_vehicle_marker(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const geometry::Pose2d& pose
) {
    const std::array<utils::Position2d, 5> local_chassis = {
        utils::pos2d( 1.25,  0.00),
        utils::pos2d( 0.70, -0.46),
        utils::pos2d(-0.60, -0.46),
        utils::pos2d(-0.60,  0.46),
        utils::pos2d( 0.70,  0.46)
    };
    std::array<ImVec2, 5> screen_chassis{};
    for (size_t i = 0; i < local_chassis.size(); ++i) {
        screen_chassis[i] = viewport.to_screen(
            pose.transform_point(local_chassis[i])
        );
    }

    draw_list->AddConvexPolyFilled(
        screen_chassis.data(),
        static_cast<int32_t>(screen_chassis.size()),
        IM_COL32(0, 185, 155, 235)
    );
    draw_list->AddPolyline(
        screen_chassis.data(),
        static_cast<int32_t>(screen_chassis.size()),
        IM_COL32(125, 255, 225, 255),
        ImDrawFlags_Closed,
        1.5f
    );
}

bool draw_wrapping_checkbox(
    const char* label,
    bool* value,
    float spacing
) {
    const ImGuiStyle& style = ImGui::GetStyle();
    const float checkbox_w =
        ImGui::GetFrameHeight() + style.ItemInnerSpacing.x + ImGui::CalcTextSize(label).x;
    const float next_right_x = ImGui::GetItemRectMax().x + spacing + checkbox_w;
    const float panel_right_x = ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x;
    if (next_right_x <= panel_right_x) {
        ImGui::SameLine(0.0f, spacing);
    }
    return ImGui::Checkbox(label, value);
}

} // namespace ui

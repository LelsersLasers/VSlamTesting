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
    return ImVec2(
        this->origin_px.x - static_cast<float>(y_m) * this->px_per_m,
        this->origin_px.y - static_cast<float>(x_m) * this->px_per_m
    );
}

ImU32 cone_color_to_imgui(
    perception::ConeColor color,
    uint8_t alpha
) noexcept {
    const perception::RgbColor rgb = perception::cone_color_to_rgb(color);
    return IM_COL32(rgb.r, rgb.g, rgb.b, alpha);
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
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> solver(cov_m2);
    if (solver.info() != Eigen::Success) {
        return;
    }

    const Eigen::Vector2d evals = solver.eigenvalues();
    const Eigen::Matrix2d evecs = solver.eigenvectors();
    const double sigma_0_m = sigma_scale * std::sqrt(std::max(0.0, evals(0)));
    const double sigma_1_m = sigma_scale * std::sqrt(std::max(0.0, evals(1)));
    const Eigen::Vector2d axis_0_m = sigma_0_m * evecs.col(0);
    const Eigen::Vector2d axis_1_m = sigma_1_m * evecs.col(1);
    const Eigen::Vector2d center_m = utils::siValue(center_pos);

    std::array<ImVec2, DEFAULT_ELLIPSE_SEGMENTS> pts{};
    for (int32_t i = 0; i < DEFAULT_ELLIPSE_SEGMENTS; ++i) {
        const double angle_rad =
            (2.0 * std::numbers::pi * static_cast<double>(i)) /
            static_cast<double>(DEFAULT_ELLIPSE_SEGMENTS);
        const Eigen::Vector2d pt_m =
            center_m + std::cos(angle_rad) * axis_0_m + std::sin(angle_rad) * axis_1_m;
        pts[static_cast<size_t>(i)] = viewport.to_screen(utils::pos2d(pt_m));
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

} // namespace ui

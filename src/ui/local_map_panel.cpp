#include "ui/local_map_panel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <numbers>
#include <string>

#include <Eigen/Eigenvalues>

namespace ui {

// Holds the uniform scale and screen-space origin for mapping vehicle coordinates to pixels.
struct MapTransform {
    ImVec2 origin_px{0.0f, 0.0f};
    float px_per_m{1.0f};
};

// Converts a 2D ISO 8855 vehicle-frame position ($+X_v$ forward/up, $+Y_v$ left) to screen pixels:
// $$ u_s = u_0 - s \cdot Y_v, \quad v_s = v_0 - s \cdot X_v $$
static ImVec2 world_to_screen(
    const MapTransform& tf,
    const utils::Position2d& pos
) noexcept {
    const double x_m = utils::siValue(utils::x(pos));
    const double y_m = utils::siValue(utils::y(pos));
    return ImVec2(
        tf.origin_px.x - static_cast<float>(y_m) * tf.px_per_m,
        tf.origin_px.y - static_cast<float>(x_m) * tf.px_per_m
    );
}

// Converts a ConeColor enum value to an ImGui RGBA packed integer using the shared RGB palette.
static ImU32 cone_color_to_imgui(
    perception::ConeColor color,
    uint8_t alpha
) noexcept {
    const perception::RgbColor rgb = perception::cone_color_to_rgb(color);
    return IM_COL32(rgb.r, rgb.g, rgb.b, alpha);
}

// Draws metric grid lines, distance labels, calibrated camera FOV frustum, and the ego vehicle marker.
static void draw_map_background(
    ImDrawList* draw_list,
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    const MapTransform& tf,
    const mapping::CameraCalibration& calibration
) {
    // Fill dark background for the 2D map viewport.
    draw_list->AddRectFilled(
        canvas_min,
        canvas_max,
        IM_COL32(12, 15, 20, 255),
        4.0f
    );

    const ImU32 grid_col = IM_COL32(42, 48, 58, 255);
    const ImU32 axis_col = IM_COL32(75, 85, 100, 255);
    const ImU32 text_col = IM_COL32(150, 160, 175, 220);

    // Draw horizontal grid lines at longitudinal increments along $+X_v$.
    for (utils::Length x_line = utils::length(0.0);
         x_line <= LOCAL_MAP_MAX_X;
         x_line += LOCAL_MAP_GRID_STEP) {
        const ImVec2 left_pt = world_to_screen(
            tf,
            utils::vector2(x_line, LOCAL_MAP_HALF_Y)
        );
        const ImVec2 right_pt = world_to_screen(
            tf,
            utils::vector2(x_line, -LOCAL_MAP_HALF_Y)
        );
        const ImU32 col = (x_line == utils::length(0.0)) ? axis_col : grid_col;
        draw_list->AddLine(left_pt, right_pt, col, 1.0f);

        if (x_line > utils::length(0.0)) {
            const std::string label = std::format(
                "{:.0f}m",
                utils::siValue(x_line)
            );
            draw_list->AddText(
                ImVec2(right_pt.x - 34.0f, right_pt.y - 15.0f),
                text_col,
                label.c_str()
            );
        }
    }

    // Draw vertical grid lines at lateral increments along $+Y_v$ (left) and $-Y_v$ (right).
    for (utils::Length y_line = -LOCAL_MAP_HALF_Y;
         y_line <= LOCAL_MAP_HALF_Y;
         y_line += LOCAL_MAP_GRID_STEP) {
        const ImVec2 bottom_pt = world_to_screen(
            tf,
            utils::vector2(LOCAL_MAP_MIN_X, y_line)
        );
        const ImVec2 top_pt = world_to_screen(
            tf,
            utils::vector2(LOCAL_MAP_MAX_X, y_line)
        );
        const ImU32 col = (y_line == utils::length(0.0)) ? axis_col : grid_col;
        draw_list->AddLine(bottom_pt, top_pt, col, 1.0f);
    }

    // Draw calibrated camera horizontal FOV boundary rays from $(X_{\text{cam}}, Y_{\text{cam}})$:
    // $$ \psi_{\pm} = \psi_{\text{cam}} \pm \frac{\text{HFOV}}{2}, \quad Y_{\pm}(X_{\max}) = Y_{\text{cam}} + (X_{\max} - X_{\text{cam}})\tan(\psi_{\pm}) $$
    const utils::Length cam_x = utils::x(calibration.position);
    const utils::Length cam_y = utils::y(calibration.position);
    const utils::Length dx_fov = LOCAL_MAP_MAX_X - cam_x;
    const double yaw_rad = utils::siValue(calibration.yaw);
    const double half_fov_rad = 0.5 * utils::siValue(calibration.hfov);

    const utils::Length fov_left_y = cam_y + dx_fov * std::tan(yaw_rad + half_fov_rad);
    const utils::Length fov_right_y = cam_y + dx_fov * std::tan(yaw_rad - half_fov_rad);

    const ImVec2 cam_origin_pt = world_to_screen(tf, utils::vector2(cam_x, cam_y));
    const ImVec2 fov_left_pt = world_to_screen(
        tf,
        utils::vector2(LOCAL_MAP_MAX_X, fov_left_y)
    );
    const ImVec2 fov_right_pt = world_to_screen(
        tf,
        utils::vector2(LOCAL_MAP_MAX_X, fov_right_y)
    );
    const ImU32 fov_col = IM_COL32(80, 150, 140, 90);
    draw_list->AddLine(cam_origin_pt, fov_left_pt, fov_col, 1.2f);
    draw_list->AddLine(cam_origin_pt, fov_right_pt, fov_col, 1.2f);

    // Draw ego vehicle chassis icon at $(0, 0)$ pointing upward ($+X_v$ forward).
    const ImVec2 car_nose = world_to_screen(tf, utils::pos2d(1.2, 0.0));
    const ImVec2 car_fl = world_to_screen(tf, utils::pos2d(0.7, 0.45));
    const ImVec2 car_fr = world_to_screen(tf, utils::pos2d(0.7, -0.45));
    const ImVec2 car_rl = world_to_screen(tf, utils::pos2d(-0.6, 0.45));
    const ImVec2 car_rr = world_to_screen(tf, utils::pos2d(-0.6, -0.45));
    const std::array<ImVec2, 5> car_poly = {car_nose, car_fr, car_rr, car_rl, car_fl};
    draw_list->AddConvexPolyFilled(
        car_poly.data(),
        static_cast<int32_t>(car_poly.size()),
        IM_COL32(0, 185, 155, 230)
    );
    draw_list->AddPolyline(
        car_poly.data(),
        static_cast<int32_t>(car_poly.size()),
        IM_COL32(120, 255, 225, 255),
        ImDrawFlags_Closed,
        1.5f
    );
}

// Renders a single cone's $2\sigma$ covariance ellipse via eigendecomposition $\Sigma_g = V \Lambda V^\top$:
// $$ \mathbf{e}(\alpha) = \boldsymbol{\mu} + k_\sigma \left(\sqrt{\lambda_0}\cos\alpha\,\mathbf{v}_0 + \sqrt{\lambda_1}\sin\alpha\,\mathbf{v}_1\right), \quad \alpha \in [0, 2\pi) $$
static void draw_cone_with_uncertainty(
    ImDrawList* draw_list,
    const MapTransform& tf,
    const mapping::LocalConeObservation& obs
) {
    // Compute eigenvalues and eigenvectors of the 2x2 position covariance matrix.
    const Eigen::Matrix2d cov_m2 = utils::siValue(obs.covariance);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> solver(cov_m2);
    if (solver.info() != Eigen::Success) {
        return;
    }

    const Eigen::Vector2d evals = solver.eigenvalues();
    const Eigen::Matrix2d evecs = solver.eigenvectors();

    // Scale principal axes by LOCAL_MAP_ELLIPSE_SIGMA standard deviations in meters.
    const double sigma_0_m =
        LOCAL_MAP_ELLIPSE_SIGMA * std::sqrt(std::max(0.0, evals(0)));
    const double sigma_1_m =
        LOCAL_MAP_ELLIPSE_SIGMA * std::sqrt(std::max(0.0, evals(1)));
    const Eigen::Vector2d axis_0_m = sigma_0_m * evecs.col(0);
    const Eigen::Vector2d axis_1_m = sigma_1_m * evecs.col(1);
    const Eigen::Vector2d center_m = utils::siValue(obs.position);

    // Sample points along the rotated uncertainty ellipse in vehicle coordinates.
    std::array<ImVec2, LOCAL_MAP_ELLIPSE_SEGMENTS> ellipse_pts{};
    for (int32_t i = 0; i < LOCAL_MAP_ELLIPSE_SEGMENTS; ++i) {
        const double angle_rad =
            (2.0 * std::numbers::pi * static_cast<double>(i)) /
            static_cast<double>(LOCAL_MAP_ELLIPSE_SEGMENTS);
        const Eigen::Vector2d pt_m =
            center_m + std::cos(angle_rad) * axis_0_m + std::sin(angle_rad) * axis_1_m;
        ellipse_pts[static_cast<size_t>(i)] = world_to_screen(
            tf,
            utils::pos2d(pt_m.x(), pt_m.y())
        );
    }

    // Draw translucent ellipse fill, solid ellipse outline, and cone center marker.
    const ImU32 fill_col = cone_color_to_imgui(obs.color, 45);
    const ImU32 stroke_col = cone_color_to_imgui(obs.color, 210);
    const ImU32 center_col = cone_color_to_imgui(obs.color, 255);

    draw_list->AddConvexPolyFilled(
        ellipse_pts.data(),
        LOCAL_MAP_ELLIPSE_SEGMENTS,
        fill_col
    );
    draw_list->AddPolyline(
        ellipse_pts.data(),
        LOCAL_MAP_ELLIPSE_SEGMENTS,
        stroke_col,
        ImDrawFlags_Closed,
        1.5f
    );

    const ImVec2 center_px = world_to_screen(tf, obs.position);
    draw_list->AddCircleFilled(center_px, 4.5f, center_col, 16);
}

void draw_local_map_panel(
    const char* panel_id,
    const char* title,
    const std::vector<mapping::LocalConeObservation>& cones,
    const mapping::CameraCalibration& calibration,
    ImVec2 panel_size
) {
    if (ImGui::BeginChild(panel_id, panel_size, ImGuiChildFlags_Borders)) {
        ImGui::Text("%s (%zu cones)", title, cones.size());
        ImGui::Separator();

        const ImVec2 avail = ImGui::GetContentRegionAvail();
        if (avail.x > 10.0f && avail.y > 10.0f) {
            const ImVec2 canvas_min = ImGui::GetCursorScreenPos();
            const ImVec2 canvas_max(
                canvas_min.x + avail.x,
                canvas_min.y + avail.y
            );

            // Compute uniform pixels-per-meter scale preserving aspect ratio:
            // $$ s = \min\left(\frac{W_{\text{usable}}}{2 Y_{\text{half}}},\; \frac{H_{\text{usable}}}{X_{\max} - X_{\min}}\right) $$
            const double span_x_m = utils::siValue(LOCAL_MAP_MAX_X - LOCAL_MAP_MIN_X);
            const double span_y_m = utils::siValue(2.0 * LOCAL_MAP_HALF_Y);
            const float pad_px = 12.0f;
            const float usable_w = std::max(1.0f, avail.x - 2.0f * pad_px);
            const float usable_h = std::max(1.0f, avail.y - 2.0f * pad_px);
            const float px_per_m = std::min(
                usable_w / static_cast<float>(span_y_m),
                usable_h / static_cast<float>(span_x_m)
            );

            // Place vehicle $(0, 0)$ horizontally centered and offset from the bottom by $-X_{\min}$.
            const float bottom_margin_m = static_cast<float>(
                utils::siValue(-LOCAL_MAP_MIN_X)
            );
            const MapTransform tf{
                .origin_px = ImVec2(
                    canvas_min.x + avail.x * 0.5f,
                    canvas_max.y - pad_px - bottom_margin_m * px_per_m
                ),
                .px_per_m = px_per_m
            };

            ImDrawList* draw_list = ImGui::GetWindowDrawList();
            draw_list->PushClipRect(canvas_min, canvas_max, true);

            draw_map_background(draw_list, canvas_min, canvas_max, tf, calibration);
            for (const mapping::LocalConeObservation& obs : cones) {
                draw_cone_with_uncertainty(draw_list, tf, obs);
            }

            draw_list->PopClipRect();
            ImGui::Dummy(avail);
        }
    }
    ImGui::EndChild();
}

} // namespace ui

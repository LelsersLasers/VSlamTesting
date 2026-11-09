#include "ui/global_map_panel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <numbers>
#include <string>

#include <Eigen/Eigenvalues>

namespace ui {

namespace {

// Holds the uniform scale and screen-space origin mapping ISO 8855 world coordinates
// ($+X_w$ up, $+Y_w$ left) to ImGui screen pixels.
struct WorldViewportTransform {
    ImVec2 origin_px{0.0f, 0.0f};
    float px_per_m{1.0f};
    double min_x_m{-5.0};
    double max_x_m{25.0};
    double min_y_m{-15.0};
    double max_y_m{15.0};
};

// Maps a 2D world position $(X_w, Y_w)$ to screen coordinates $(u_s, v_s)$:
// $$ u_s = u_0 - s \cdot Y_w, \quad v_s = v_0 - s \cdot X_w $$
[[nodiscard]] ImVec2 world_to_screen(
    const WorldViewportTransform& tf,
    const utils::Position2d& pos
) noexcept {
    const double x_m = utils::siValue(utils::x(pos));
    const double y_m = utils::siValue(utils::y(pos));
    return ImVec2(
        tf.origin_px.x - static_cast<float>(y_m) * tf.px_per_m,
        tf.origin_px.y - static_cast<float>(x_m) * tf.px_per_m
    );
}

// Computes an auto-framing WorldViewportTransform that encompasses the trajectory and active cones.
[[nodiscard]] WorldViewportTransform compute_world_viewport(
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    const SlamSnapshot& snapshot
) noexcept {
    double min_x = -2.0;
    double max_x = 18.0;
    double min_y = -10.0;
    double max_y = 10.0;

    auto expand_bounds = [&](const utils::Position2d& pt) {
        const double x = utils::siValue(utils::x(pt));
        const double y = utils::siValue(utils::y(pt));
        if (std::isfinite(x) && std::isfinite(y)) {
            min_x = std::min(min_x, x);
            max_x = std::max(max_x, x);
            min_y = std::min(min_y, y);
            max_y = std::max(max_y, y);
        }
    };

    for (const odometry::TrajectoryNode& node : snapshot.trajectory) {
        expand_bounds(node.world_from_vehicle.translation);
    }
    for (const WorldProjectedCone& cone : snapshot.current_world_cones) {
        expand_bounds(cone.world_position);
    }
    expand_bounds(snapshot.odometry.current_pose.translation);

    const double margin_m = utils::siValue(GLOBAL_MAP_MARGIN);
    min_x -= margin_m;
    max_x += margin_m;
    min_y -= margin_m;
    max_y += margin_m;

    const double min_span_m = utils::siValue(GLOBAL_MAP_MIN_SPAN);
    const double span_x = std::max(min_span_m, max_x - min_x);
    const double span_y = std::max(min_span_m, max_y - min_y);
    const double center_x = 0.5 * (min_x + max_x);
    const double center_y = 0.5 * (min_y + max_y);

    const float pad_px = 10.0f;
    const float avail_w = std::max(1.0f, (canvas_max.x - canvas_min.x) - 2.0f * pad_px);
    const float avail_h = std::max(1.0f, (canvas_max.y - canvas_min.y) - 2.0f * pad_px);
    const float px_per_m = std::min(
        avail_w / static_cast<float>(span_y),
        avail_h / static_cast<float>(span_x)
    );

    const float screen_center_x = 0.5f * (canvas_min.x + canvas_max.x);
    const float screen_center_y = 0.5f * (canvas_min.y + canvas_max.y);

    // Since $u_s = u_0 - s Y_w$ and $v_s = v_0 - s X_w$, placing $(center_x, center_y)$ at screen center yields:
    const ImVec2 origin_px(
        screen_center_x + static_cast<float>(center_y) * px_per_m,
        screen_center_y + static_cast<float>(center_x) * px_per_m
    );

    const double half_vis_y = static_cast<double>(avail_w) / (2.0 * static_cast<double>(px_per_m));
    const double half_vis_x = static_cast<double>(avail_h) / (2.0 * static_cast<double>(px_per_m));

    return WorldViewportTransform{
        .origin_px = origin_px,
        .px_per_m = px_per_m,
        .min_x_m = center_x - half_vis_x,
        .max_x_m = center_x + half_vis_x,
        .min_y_m = center_y - half_vis_y,
        .max_y_m = center_y + half_vis_y
    };
}

// Maps an estimated speed $v \in [0, v_{\max}]$ to a smooth RGB color ramp
// (Blue -> Cyan/Teal -> Warm Amber/Orange, matching sample_ui.png).
[[nodiscard]] ImU32 speed_to_color(utils::Speed speed, uint8_t alpha = 255) noexcept {
    const double max_v = utils::siValue(GLOBAL_MAP_MAX_COLOR_SPEED);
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

// Selects a clean metric grid spacing (5m, 10m, 20m, 50m) based on viewport span.
[[nodiscard]] double choose_grid_step_m(const WorldViewportTransform& tf) noexcept {
    const double max_span = std::max(tf.max_x_m - tf.min_x_m, tf.max_y_m - tf.min_y_m);
    if (max_span > 160.0) {
        return 25.0;
    }
    if (max_span > 75.0) {
        return 10.0;
    }
    return 5.0;
}

// Draws the dark map background, adaptive metric grid lines, and world origin axes.
void draw_world_grid(
    ImDrawList* draw_list,
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    const WorldViewportTransform& tf
) {
    draw_list->AddRectFilled(
        canvas_min,
        canvas_max,
        IM_COL32(10, 13, 18, 255),
        4.0f
    );

    const double step_m = choose_grid_step_m(tf);
    const ImU32 grid_col = IM_COL32(36, 42, 52, 255);
    const ImU32 axis_col = IM_COL32(70, 82, 98, 255);
    const ImU32 text_col = IM_COL32(135, 145, 160, 200);

    const double first_x = std::floor(tf.min_x_m / step_m) * step_m;
    for (double x_m = first_x; x_m <= tf.max_x_m; x_m += step_m) {
        const bool is_origin = (std::abs(x_m) < 1.0e-3);
        const ImVec2 p0 = world_to_screen(tf, utils::pos2d(x_m, tf.max_y_m));
        const ImVec2 p1 = world_to_screen(tf, utils::pos2d(x_m, tf.min_y_m));
        draw_list->AddLine(p0, p1, is_origin ? axis_col : grid_col, 1.0f);

        if (!is_origin) {
            const std::string label = std::format("{:.0f}m", x_m);
            draw_list->AddText(
                ImVec2(canvas_min.x + 6.0f, p0.y - 14.0f),
                text_col,
                label.c_str()
            );
        }
    }

    const double first_y = std::floor(tf.min_y_m / step_m) * step_m;
    for (double y_m = first_y; y_m <= tf.max_y_m; y_m += step_m) {
        const bool is_origin = (std::abs(y_m) < 1.0e-3);
        const ImVec2 p0 = world_to_screen(tf, utils::pos2d(tf.min_x_m, y_m));
        const ImVec2 p1 = world_to_screen(tf, utils::pos2d(tf.max_x_m, y_m));
        draw_list->AddLine(p0, p1, is_origin ? axis_col : grid_col, 1.0f);
    }
}

// Draws a $2\sigma$ 2D covariance ellipse centered at center_pos in world coordinates.
void draw_world_covariance_ellipse(
    ImDrawList* draw_list,
    const WorldViewportTransform& tf,
    const utils::Position2d& center_pos,
    const Eigen::Matrix2d& cov_m2,
    ImU32 fill_col,
    ImU32 stroke_col,
    float stroke_width = 1.3f
) {
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> solver(cov_m2);
    if (solver.info() != Eigen::Success) {
        return;
    }

    const Eigen::Vector2d evals = solver.eigenvalues();
    const Eigen::Matrix2d evecs = solver.eigenvectors();
    const double sigma_0_m =
        GLOBAL_MAP_ELLIPSE_SIGMA * std::sqrt(std::max(0.0, evals(0)));
    const double sigma_1_m =
        GLOBAL_MAP_ELLIPSE_SIGMA * std::sqrt(std::max(0.0, evals(1)));
    const Eigen::Vector2d axis_0_m = sigma_0_m * evecs.col(0);
    const Eigen::Vector2d axis_1_m = sigma_1_m * evecs.col(1);
    const Eigen::Vector2d center_m = utils::siValue(center_pos);

    std::array<ImVec2, GLOBAL_MAP_ELLIPSE_SEGMENTS> pts{};
    for (int32_t i = 0; i < GLOBAL_MAP_ELLIPSE_SEGMENTS; ++i) {
        const double angle_rad =
            (2.0 * std::numbers::pi * static_cast<double>(i)) /
            static_cast<double>(GLOBAL_MAP_ELLIPSE_SEGMENTS);
        const Eigen::Vector2d pt_m =
            center_m + std::cos(angle_rad) * axis_0_m + std::sin(angle_rad) * axis_1_m;
        pts[static_cast<size_t>(i)] =
            world_to_screen(tf, utils::pos2d(pt_m.x(), pt_m.y()));
    }

    draw_list->AddConvexPolyFilled(
        pts.data(),
        GLOBAL_MAP_ELLIPSE_SEGMENTS,
        fill_col
    );
    draw_list->AddPolyline(
        pts.data(),
        GLOBAL_MAP_ELLIPSE_SEGMENTS,
        stroke_col,
        ImDrawFlags_Closed,
        stroke_width
    );
}

// Draws currently observed cones projected into the world frame with their world uncertainty ellipses.
void draw_world_cones(
    ImDrawList* draw_list,
    const WorldViewportTransform& tf,
    const std::vector<WorldProjectedCone>& world_cones
) {
    for (const WorldProjectedCone& cone : world_cones) {
        const perception::RgbColor rgb = perception::cone_color_to_rgb(cone.color);
        const uint8_t fill_a = cone.is_registration_inlier ? 45 : 22;
        const uint8_t stroke_a = cone.is_registration_inlier ? 215 : 120;

        draw_world_covariance_ellipse(
            draw_list,
            tf,
            cone.world_position,
            utils::siValue(cone.world_covariance),
            IM_COL32(rgb.r, rgb.g, rgb.b, fill_a),
            IM_COL32(rgb.r, rgb.g, rgb.b, stroke_a),
            cone.is_registration_inlier ? 1.5f : 1.0f
        );

        const ImVec2 pt_px = world_to_screen(tf, cone.world_position);
        draw_list->AddCircleFilled(
            pt_px,
            cone.is_registration_inlier ? 4.2f : 3.2f,
            IM_COL32(rgb.r, rgb.g, rgb.b, 245),
            14
        );
    }
}

// Draws the historical vehicle trajectory colored by estimated speed, plus start marker.
void draw_speed_colored_trajectory(
    ImDrawList* draw_list,
    const WorldViewportTransform& tf,
    const std::vector<odometry::TrajectoryNode>& trajectory
) {
    if (trajectory.empty()) {
        return;
    }

    // Draw segments colored by smoothed speed (or muted grey when coasting/unobservable).
    for (size_t i = 1; i < trajectory.size(); ++i) {
        const odometry::TrajectoryNode& prev = trajectory[i - 1];
        const odometry::TrajectoryNode& curr = trajectory[i];

        const ImVec2 p0 = world_to_screen(tf, prev.world_from_vehicle.translation);
        const ImVec2 p1 = world_to_screen(tf, curr.world_from_vehicle.translation);

        const ImU32 seg_col = curr.pose_observable
            ? speed_to_color(curr.smoothed_speed, 240)
            : IM_COL32(160, 165, 175, 145);
        const float thickness = curr.pose_observable ? 3.2f : 1.8f;
        draw_list->AddLine(p0, p1, seg_col, thickness);
    }

    // Draw anchor marker at the initial world pose $T_{w \leftarrow v_0} = (0, 0, 0)$.
    const ImVec2 start_px =
        world_to_screen(tf, trajectory.front().world_from_vehicle.translation);
    draw_list->AddCircleFilled(start_px, 4.5f, IM_COL32(230, 240, 255, 230), 16);
    draw_list->AddText(
        ImVec2(start_px.x + 6.0f, start_px.y - 7.0f),
        IM_COL32(190, 205, 225, 215),
        "START"
    );
}

// Draws the ego vehicle chassis icon oriented at current world pose $\psi_w$ and its $2\sigma$ pose ellipse.
void draw_world_vehicle_pose(
    ImDrawList* draw_list,
    const WorldViewportTransform& tf,
    const geometry::Pose2d& current_pose,
    const Eigen::Matrix3d& pose_cov
) {
    // Draw $2\sigma$ world position uncertainty ellipse around the vehicle.
    draw_world_covariance_ellipse(
        draw_list,
        tf,
        current_pose.translation,
        pose_cov.topLeftCorner<2, 2>(),
        IM_COL32(0, 210, 175, 38),
        IM_COL32(80, 255, 220, 190),
        1.4f
    );

    // Transform vehicle chassis polygon vertices into world coordinates and then to screen space.
    const std::array<utils::Position2d, 5> local_chassis = {
        utils::pos2d(1.35,  0.00),
        utils::pos2d(0.75, -0.50),
        utils::pos2d(-0.65, -0.50),
        utils::pos2d(-0.65,  0.50),
        utils::pos2d(0.75,  0.50)
    };
    std::array<ImVec2, 5> screen_chassis{};
    for (size_t i = 0; i < local_chassis.size(); ++i) {
        screen_chassis[i] = world_to_screen(
            tf,
            current_pose.transform_point(local_chassis[i])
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
        IM_COL32(130, 255, 225, 255),
        ImDrawFlags_Closed,
        1.6f
    );
}

// Draws a compact speed color-scale legend in the top-right corner of the global map canvas.
void draw_speed_legend(
    ImDrawList* draw_list,
    ImVec2 canvas_max
) {
    constexpr float bar_w = 120.0f;
    constexpr float bar_h = 8.0f;
    const float x0 = canvas_max.x - bar_w - 14.0f;
    const float y0 = canvas_max.y - 26.0f;

    draw_list->AddRectFilled(
        ImVec2(x0 - 8.0f, y0 - 18.0f),
        ImVec2(x0 + bar_w + 8.0f, y0 + bar_h + 6.0f),
        IM_COL32(16, 20, 28, 215),
        4.0f
    );

    constexpr int32_t num_steps = 16;
    const float step_w = bar_w / static_cast<float>(num_steps);
    for (int32_t i = 0; i < num_steps; ++i) {
        const double frac = (static_cast<double>(i) + 0.5) / static_cast<double>(num_steps);
        const utils::Speed s = frac * GLOBAL_MAP_MAX_COLOR_SPEED;
        const float sx0 = x0 + static_cast<float>(i) * step_w;
        draw_list->AddRectFilled(
            ImVec2(sx0, y0),
            ImVec2(sx0 + step_w + 0.5f, y0 + bar_h),
            speed_to_color(s)
        );
    }

    const std::string label = std::format(
        "Speed: 0 .. {:.0f}+ m/s",
        utils::siValue(GLOBAL_MAP_MAX_COLOR_SPEED)
    );
    draw_list->AddText(
        ImVec2(x0, y0 - 15.0f),
        IM_COL32(195, 205, 220, 230),
        label.c_str()
    );
}

// Returns an ImGui color corresponding to the current EstimatorState.
[[nodiscard]] ImVec4 estimator_state_color(odometry::EstimatorState state) noexcept {
    switch (state) {
        case odometry::EstimatorState::Initializing:
            return ImVec4(0.55f, 0.75f, 1.00f, 1.0f);
        case odometry::EstimatorState::Tracking:
            return ImVec4(0.20f, 0.92f, 0.65f, 1.0f);
        case odometry::EstimatorState::Degraded:
            return ImVec4(1.00f, 0.78f, 0.20f, 1.0f);
        case odometry::EstimatorState::Lost:
            return ImVec4(1.00f, 0.32f, 0.32f, 1.0f);
    }
    return ImVec4(0.75f, 0.75f, 0.75f, 1.0f);
}

// Renders the bottom telemetry strip showing speed, yaw rate, pose, uncertainty, scale observability, and data age.
void draw_telemetry_footer(const SlamSnapshot& snapshot) {
    const odometry::OdometryResult& odom = snapshot.odometry;
    const odometry::RegistrationResult& reg = odom.latest_registration;

    const bool is_approx_scale =
        (odom.scale_observability == odometry::ScaleObservability::Approximate);
    const char* approx_prefix = is_approx_scale ? "~" : "";

    // Format speed string respecting ScaleObservability and EstimatorState.
    std::string speed_str;
    if (!odom.smoothed_speed.has_value() ||
        odom.scale_observability == odometry::ScaleObservability::Unavailable) {
        speed_str = "N/A (Unobservable)";
    } else {
        speed_str = std::format(
            "{}{:.2f} m/s (+/-{:.2f}){}",
            approx_prefix,
            utils::siValue(*odom.smoothed_speed),
            utils::siValue(odom.speed_sigma),
            is_approx_scale ? " [APPROX]" : ""
        );
    }

    // Format yaw rate string.
    std::string yaw_rate_str;
    if (!odom.smoothed_yaw_rate.has_value()) {
        yaw_rate_str = "N/A (Unobservable)";
    } else {
        yaw_rate_str = std::format(
            "{:+.2f} rad/s ({:+.1f} deg/s, +/-{:.2f})",
            utils::siValue(*odom.smoothed_yaw_rate),
            utils::degValue(odom.smoothed_yaw_rate->numerical_value_in(mp_units::si::radian / mp_units::si::second) * mp_units::si::radian),
            utils::siValue(odom.yaw_rate_sigma)
        );
    }

    // Format world pose and 1-sigma marginal uncertainties.
    const double pose_x_m = utils::siValue(odom.current_pose.x());
    const double pose_y_m = utils::siValue(odom.current_pose.y());
    const double pose_yaw_deg = utils::degValue(odom.current_pose.yaw);
    const double sig_x_m = std::sqrt(std::max(0.0, odom.current_pose_covariance(0, 0)));
    const double sig_y_m = std::sqrt(std::max(0.0, odom.current_pose_covariance(1, 1)));
    const double sig_yaw_deg = utils::degValue(
        utils::angle(std::sqrt(std::max(0.0, odom.current_pose_covariance(2, 2))))
    );

    ImGui::TextColored(
        estimator_state_color(odom.estimator_state),
        "State: %s (%s)",
        odometry::estimator_state_to_label(odom.estimator_state),
        odometry::registration_status_to_label(reg.status)
    );
    ImGui::SameLine(0.0f, 18.0f);
    ImGui::Text("Speed: %s", speed_str.c_str());
    ImGui::SameLine(0.0f, 18.0f);
    ImGui::Text("Yaw Rate: %s", yaw_rate_str.c_str());
    ImGui::SameLine(0.0f, 18.0f);
    ImGui::Text(
        "Pose: (%s%.1fm, %s%.1fm, %+.1f deg) | 1-sig: (%.2fm, %.2fm, %.1f deg)",
        approx_prefix,
        pose_x_m,
        approx_prefix,
        pose_y_m,
        pose_yaw_deg,
        sig_x_m,
        sig_y_m,
        sig_yaw_deg
    );
    ImGui::SameLine(0.0f, 18.0f);
    ImGui::Text(
        "Inliers: %zu/%zu | RMS: %.2fm | Age: %llu fr (%.0f ms) | Odom: %.2f ms",
        reg.inlier_count,
        reg.candidate_count,
        utils::siValue(reg.rms_residual),
        static_cast<unsigned long long>(odom.frames_since_valid_pose),
        1000.0 * utils::siValue(odom.data_age),
        snapshot.compute_ms
    );
}

} // namespace

void draw_global_map_panel(
    const char* panel_id,
    const char* title,
    const SlamSnapshot& slam_snapshot,
    ImVec2 panel_size
) {
    if (ImGui::BeginChild(panel_id, panel_size, ImGuiChildFlags_Borders)) {
        ImGui::Text(
            "%s — %zu trajectory poses, %zu active world cones",
            title,
            slam_snapshot.trajectory.size(),
            slam_snapshot.current_world_cones.size()
        );
        ImGui::Separator();

        const float footer_height = ImGui::GetTextLineHeightWithSpacing() + 6.0f;
        const ImVec2 avail = ImGui::GetContentRegionAvail();
        const ImVec2 map_size(
            avail.x,
            std::max(10.0f, avail.y - footer_height)
        );

        if (map_size.x > 10.0f && map_size.y > 10.0f) {
            const ImVec2 canvas_min = ImGui::GetCursorScreenPos();
            const ImVec2 canvas_max(
                canvas_min.x + map_size.x,
                canvas_min.y + map_size.y
            );

            const WorldViewportTransform tf = compute_world_viewport(
                canvas_min,
                canvas_max,
                slam_snapshot
            );

            ImDrawList* draw_list = ImGui::GetWindowDrawList();
            draw_list->PushClipRect(canvas_min, canvas_max, true);

            draw_world_grid(draw_list, canvas_min, canvas_max, tf);
            draw_world_cones(draw_list, tf, slam_snapshot.current_world_cones);
            draw_speed_colored_trajectory(draw_list, tf, slam_snapshot.trajectory);
            draw_world_vehicle_pose(
                draw_list,
                tf,
                slam_snapshot.odometry.current_pose,
                slam_snapshot.odometry.current_pose_covariance
            );
            draw_speed_legend(draw_list, canvas_max);

            draw_list->PopClipRect();
            ImGui::Dummy(map_size);
        }

        ImGui::Separator();
        draw_telemetry_footer(slam_snapshot);
    }
    ImGui::EndChild();
}

} // namespace ui

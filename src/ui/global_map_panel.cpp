#include "ui/global_map_panel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <string>
#include <vector>

#include "ui/global_map_overlays.hpp"
#include "ui/map_canvas.hpp"

namespace ui {

namespace {

inline constexpr float MIN_ZOOM_PX_PER_M = 0.5f;
inline constexpr float MAX_ZOOM_PX_PER_M = 120.0f;

// Holds the 2D world viewport transform, framing center, and visible coordinate bounds in meters.
struct WorldViewportTransform {
    MapViewport viewport{};
    double center_x_m{0.0};
    double center_y_m{0.0};
    double min_x_m{-5.0};
    double max_x_m{25.0};
    double min_y_m{-15.0};
    double max_y_m{15.0};
};

[[nodiscard]] WorldViewportTransform make_viewport_transform(
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    double center_x_m,
    double center_y_m,
    float px_per_m,
    bool x_right_y_up
) noexcept {
    const float safe_s = std::clamp(px_per_m, MIN_ZOOM_PX_PER_M, MAX_ZOOM_PX_PER_M);
    const float canvas_w = std::max(1.0f, canvas_max.x - canvas_min.x);
    const float canvas_h = std::max(1.0f, canvas_max.y - canvas_min.y);
    const float screen_center_x = 0.5f * (canvas_min.x + canvas_max.x);
    const float screen_center_y = 0.5f * (canvas_min.y + canvas_max.y);

    const ImVec2 origin_px = x_right_y_up
        ? ImVec2(
              screen_center_x - static_cast<float>(center_x_m) * safe_s,
              screen_center_y + static_cast<float>(center_y_m) * safe_s
          )
        : ImVec2(
              screen_center_x + static_cast<float>(center_y_m) * safe_s,
              screen_center_y + static_cast<float>(center_x_m) * safe_s
          );

    const double half_w_m = static_cast<double>(canvas_w) / (2.0 * static_cast<double>(safe_s));
    const double half_h_m = static_cast<double>(canvas_h) / (2.0 * static_cast<double>(safe_s));
    const double half_vis_x = x_right_y_up ? half_w_m : half_h_m;
    const double half_vis_y = x_right_y_up ? half_h_m : half_w_m;

    return WorldViewportTransform{
        .viewport = MapViewport{
            .origin_px = origin_px,
            .px_per_m = safe_s,
            .x_right_y_up = x_right_y_up
        },
        .center_x_m = center_x_m,
        .center_y_m = center_y_m,
        .min_x_m = center_x_m - half_vis_x,
        .max_x_m = center_x_m + half_vis_x,
        .min_y_m = center_y_m - half_vis_y,
        .max_y_m = center_y_m + half_vis_y
    };
}

// Computes a SLAM-only auto-framing viewport that aligns the track's longer axis with the canvas's longer axis,
// ignoring drifted raw odometry so the true SLAM map always fills the canvas cleanly.
[[nodiscard]] WorldViewportTransform compute_world_viewport(
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    const SlamFrameData& snapshot,
    const GlobalMapDisplayOptions& options,
    const GlobalMapUiConfig& gm_cfg
) noexcept {
    double min_x = std::numeric_limits<double>::infinity();
    double max_x = -std::numeric_limits<double>::infinity();
    double min_y = std::numeric_limits<double>::infinity();
    double max_y = -std::numeric_limits<double>::infinity();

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

    expand_bounds(snapshot.current_pose.translation);
    for (const UiTrajectoryNode& opt_node : snapshot.optimized_trajectory) {
        expand_bounds(opt_node.world_from_vehicle.translation);
    }
    for (const UiLandmark& lm : snapshot.landmarks) {
        if (lm.is_active()) {
            expand_bounds(lm.position);
        }
    }
    for (const UiTrackSplineSample& sp : snapshot.track.spline_samples) {
        expand_bounds(sp.position);
    }
    if (snapshot.landmarks.empty()) {
        for (const UiWorldCone& cone : snapshot.current_world_cones) {
            if (cone.is_registration_inlier || cone.state == UiTrackState::Confirmed) {
                expand_bounds(cone.world_position);
            }
        }
    }

    if (!std::isfinite(min_x) || !std::isfinite(max_x)) {
        min_x = -2.0;
        max_x = 18.0;
        min_y = -10.0;
        max_y = 10.0;
    }

    const double raw_span_x = std::max(0.0, max_x - min_x);
    const double raw_span_y = std::max(0.0, max_y - min_y);
    const double cfg_margin_m = std::min(3.5, utils::siValue(gm_cfg.margin));
    const double margin_m = std::max(cfg_margin_m, 0.05 * std::max(raw_span_x, raw_span_y));

    const double min_span_m = std::min(16.0, utils::siValue(gm_cfg.min_span));
    const double span_x = std::max(min_span_m, raw_span_x + 2.0 * margin_m);
    const double span_y = std::max(min_span_m, raw_span_y + 2.0 * margin_m);
    const double center_x = 0.5 * (min_x + max_x);
    const double center_y = 0.5 * (min_y + max_y);

    const float pad_px = 14.0f;
    const float avail_w = std::max(1.0f, (canvas_max.x - canvas_min.x) - 2.0f * pad_px);
    const float avail_h = std::max(1.0f, (canvas_max.y - canvas_min.y) - 2.0f * pad_px);

    const bool x_right_y_up = options.auto_orient
        ? ((span_x >= span_y) == (avail_w >= avail_h))
        : options.manual_x_right_y_up;

    if (options.manual_view) {
        return make_viewport_transform(
            canvas_min,
            canvas_max,
            options.view_center_x_m,
            options.view_center_y_m,
            options.view_px_per_m,
            x_right_y_up
        );
    }

    const float px_per_m = x_right_y_up
        ? std::min(avail_w / static_cast<float>(span_x), avail_h / static_cast<float>(span_y))
        : std::min(avail_w / static_cast<float>(span_y), avail_h / static_cast<float>(span_x));

    return make_viewport_transform(
        canvas_min,
        canvas_max,
        center_x,
        center_y,
        px_per_m,
        x_right_y_up
    );
}

[[nodiscard]] double choose_grid_step_m(float px_per_m) noexcept {
    constexpr std::array<double, 8> candidates = {1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0};
    constexpr float target_spacing_px = 65.0f;
    for (double step : candidates) {
        if (static_cast<float>(step) * px_per_m >= target_spacing_px) {
            return step;
        }
    }
    return candidates.back();
}

void draw_world_grid(
    ImDrawList* draw_list,
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    const WorldViewportTransform& tf
) {
    draw_list->AddRectFilled(canvas_min, canvas_max, IM_COL32(12, 15, 20, 255), 4.0f);

    const double step_m = choose_grid_step_m(tf.viewport.px_per_m);
    const ImU32 grid_col = IM_COL32(34, 40, 50, 255);
    const ImU32 axis_col = IM_COL32(68, 80, 96, 255);
    const ImU32 text_col = IM_COL32(145, 158, 175, 215);

    const double first_x = std::floor(tf.min_x_m / step_m) * step_m;
    for (double x_m = first_x; x_m <= tf.max_x_m; x_m += step_m) {
        const bool is_origin = (std::abs(x_m) < 1.0e-3);
        const ImVec2 p0 = tf.viewport.to_screen(utils::pos2d(x_m, tf.min_y_m));
        const ImVec2 p1 = tf.viewport.to_screen(utils::pos2d(x_m, tf.max_y_m));
        draw_list->AddLine(p0, p1, is_origin ? axis_col : grid_col, 1.0f);

        const std::string label = std::format("{:.0f}", x_m);
        if (tf.viewport.x_right_y_up) {
            if (p0.x > canvas_min.x + 28.0f && p0.x < canvas_max.x - 24.0f) {
                draw_list->AddText(
                    ImVec2(p0.x + 3.0f, canvas_max.y - 16.0f),
                    text_col,
                    label.c_str()
                );
            }
        } else {
            if (p0.y > canvas_min.y + 14.0f && p0.y < canvas_max.y - 18.0f) {
                draw_list->AddText(
                    ImVec2(canvas_min.x + 5.0f, p0.y - 14.0f),
                    text_col,
                    label.c_str()
                );
            }
        }
    }

    const double first_y = std::floor(tf.min_y_m / step_m) * step_m;
    for (double y_m = first_y; y_m <= tf.max_y_m; y_m += step_m) {
        const bool is_origin = (std::abs(y_m) < 1.0e-3);
        const ImVec2 p0 = tf.viewport.to_screen(utils::pos2d(tf.min_x_m, y_m));
        const ImVec2 p1 = tf.viewport.to_screen(utils::pos2d(tf.max_x_m, y_m));
        draw_list->AddLine(p0, p1, is_origin ? axis_col : grid_col, 1.0f);

        const std::string label = std::format("{:.0f}", y_m);
        if (tf.viewport.x_right_y_up) {
            if (p0.y > canvas_min.y + 14.0f && p0.y < canvas_max.y - 20.0f) {
                draw_list->AddText(
                    ImVec2(canvas_min.x + 5.0f, p0.y - 14.0f),
                    text_col,
                    label.c_str()
                );
            }
        } else {
            if (p0.x > canvas_min.x + 28.0f && p0.x < canvas_max.x - 24.0f) {
                draw_list->AddText(
                    ImVec2(p0.x + 3.0f, canvas_max.y - 16.0f),
                    text_col,
                    label.c_str()
                );
            }
        }
    }
}

void draw_world_cones(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const std::vector<UiWorldCone>& world_cones,
    double ellipse_sigma,
    bool show_ellipses,
    bool show_labels
) {
    const float base_r = std::clamp(0.42f * viewport.px_per_m, 2.2f, 4.4f);
    for (const UiWorldCone& cone : world_cones) {
        if (show_ellipses) {
            const uint8_t fill_a = cone.is_registration_inlier ? 45 : 22;
            const uint8_t stroke_a = cone.is_registration_inlier ? 215 : 120;

            draw_covariance_ellipse(
                draw_list,
                viewport,
                cone.world_position,
                utils::siValue(cone.world_covariance),
                ellipse_sigma,
                cone_color_to_imgui(cone.color, fill_a),
                cone_color_to_imgui(cone.color, stroke_a),
                cone.is_registration_inlier ? 1.5f : 1.0f
            );
        }

        const ImVec2 pt_px = viewport.to_screen(cone.world_position);
        draw_list->AddCircleFilled(
            pt_px,
            cone.is_registration_inlier ? base_r : std::max(1.8f, base_r * 0.78f),
            cone_color_to_imgui(cone.color, 245),
            12
        );

        if (show_labels) {
            const std::string label = std::format("T#{}", cone.track_id);
            draw_list->AddText(
                ImVec2(pt_px.x + base_r + 3.0f, pt_px.y - 7.0f),
                IM_COL32(235, 242, 252, 235),
                label.c_str()
            );
        }
    }
}

void draw_rejected_landmark(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const UiLandmark& lm,
    uint64_t current_frame,
    bool show_ellipses,
    const UiConfig& ui_config
) {
    const bool recently_rejected =
        (current_frame <= lm.last_observed_frame + ui_config.global_map.recent_rejection_display_frames);
    if (show_ellipses && recently_rejected) {
        draw_covariance_ellipse(
            draw_list,
            viewport,
            lm.position,
            utils::siValue(lm.marginal_covariance),
            ui_config.ellipse_sigma,
            IM_COL32(175, 75, 75, 14),
            IM_COL32(205, 95, 95, 65),
            1.0f
        );
    }

    const ImVec2 pt_px = viewport.to_screen(lm.position);
    const float cross_r = std::clamp(0.32f * viewport.px_per_m, 2.0f, 3.2f);
    const ImU32 rej_col = recently_rejected
        ? IM_COL32(225, 95, 95, 185)
        : IM_COL32(195, 85, 85, 120);
    draw_list->AddLine(
        ImVec2(pt_px.x - cross_r, pt_px.y - cross_r),
        ImVec2(pt_px.x + cross_r, pt_px.y + cross_r),
        rej_col,
        1.3f
    );
    draw_list->AddLine(
        ImVec2(pt_px.x - cross_r, pt_px.y + cross_r),
        ImVec2(pt_px.x + cross_r, pt_px.y - cross_r),
        rej_col,
        1.3f
    );
}

void draw_tentative_landmark(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const UiLandmark& lm,
    ImVec2 vehicle_px,
    bool observed_now,
    double ellipse_sigma,
    bool show_ellipses,
    bool show_labels,
    bool show_details
) {
    const ImVec2 pt_px = viewport.to_screen(lm.position);
    if (show_details && observed_now) {
        draw_list->AddLine(vehicle_px, pt_px, cone_color_to_imgui(lm.color, 95), 1.1f);
    }

    if (show_ellipses) {
        draw_covariance_ellipse(
            draw_list,
            viewport,
            lm.position,
            utils::siValue(lm.marginal_covariance),
            ellipse_sigma,
            cone_color_to_imgui(lm.color, observed_now ? 32 : 14),
            cone_color_to_imgui(lm.color, observed_now ? 185 : 100),
            observed_now ? 1.3f : 1.0f
        );
    }

    const float r = std::clamp(0.36f * viewport.px_per_m, 1.9f, 4.0f);
    draw_list->AddCircle(
        pt_px,
        r,
        cone_color_to_imgui(lm.color, observed_now ? 235 : 155),
        12,
        1.4f
    );
    if (r >= 2.8f) {
        draw_list->AddCircleFilled(
            pt_px,
            r * 0.38f,
            cone_color_to_imgui(lm.color, observed_now ? 225 : 135),
            8
        );
    }

    if (observed_now && (show_details || viewport.px_per_m >= 8.0f)) {
        draw_list->AddCircle(pt_px, r + 2.0f, IM_COL32(120, 245, 255, 190), 12, 1.2f);
    }

    if (observed_now && show_labels) {
        const std::string label = std::format("L#{}? ({})", lm.id, lm.observation_count);
        draw_list->AddText(
            ImVec2(pt_px.x + r + 4.0f, pt_px.y - 7.0f),
            IM_COL32(235, 215, 155, 235),
            label.c_str()
        );
    }
}

void draw_confirmed_landmark(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const UiLandmark& lm,
    ImVec2 vehicle_px,
    bool observed_now,
    double ellipse_sigma,
    bool show_ellipses,
    bool show_labels,
    bool show_details
) {
    const ImVec2 pt_px = viewport.to_screen(lm.position);
    if (show_details && observed_now) {
        draw_list->AddLine(vehicle_px, pt_px, cone_color_to_imgui(lm.color, 105), 1.2f);
        if (show_ellipses) {
            draw_covariance_ellipse(
                draw_list,
                viewport,
                lm.position,
                utils::siValue(lm.latest_observation_covariance),
                ellipse_sigma,
                IM_COL32(0, 0, 0, 0),
                cone_color_to_imgui(lm.color, 75),
                0.9f
            );
        }
    }

    if (show_ellipses) {
        draw_covariance_ellipse(
            draw_list,
            viewport,
            lm.position,
            utils::siValue(lm.marginal_covariance),
            ellipse_sigma,
            cone_color_to_imgui(lm.color, observed_now ? 55 : 24),
            cone_color_to_imgui(lm.color, observed_now ? 235 : 135),
            observed_now ? 1.7f : 1.2f
        );
    }

    const float r = std::clamp(0.42f * viewport.px_per_m, 2.2f, 4.5f);
    draw_list->AddCircleFilled(
        pt_px,
        r,
        cone_color_to_imgui(lm.color, observed_now ? 255 : 225),
        12
    );
    if (show_details || viewport.px_per_m >= 7.0f) {
        draw_list->AddCircle(
            pt_px,
            r + 0.8f,
            IM_COL32(245, 250, 255, observed_now ? 235 : 120),
            12,
            1.1f
        );
    }

    if (observed_now && (show_details || viewport.px_per_m >= 7.0f)) {
        draw_list->AddCircle(pt_px, r + 2.4f, IM_COL32(120, 245, 255, 215), 14, 1.3f);
    }

    if (observed_now && show_labels) {
        const std::string label = std::format("L#{}", lm.id);
        draw_list->AddText(
            ImVec2(pt_px.x + r + 4.0f, pt_px.y - 7.0f),
            IM_COL32(235, 242, 252, 245),
            label.c_str()
        );
    }
}

// Single-pass bucketing renders Rejected -> historical Tentative -> historical Confirmed ->
// active Tentative -> active Confirmed without scanning the landmark array 5 times.
void draw_persistent_landmarks(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const SlamFrameData& snapshot,
    const GlobalMapDisplayOptions& options,
    const UiConfig& ui_config
) {
    if (snapshot.landmarks.empty()) {
        draw_world_cones(
            draw_list,
            viewport,
            snapshot.current_world_cones,
            ui_config.ellipse_sigma,
            options.show_ellipses,
            options.show_labels
        );
        return;
    }

    enum Bucket : size_t {
        kRejected = 0,
        kHistTentative = 1,
        kHistConfirmed = 2,
        kActiveTentative = 3,
        kActiveConfirmed = 4,
        kNumBuckets = 5
    };
    std::array<std::vector<const UiLandmark*>, kNumBuckets> buckets{};
    for (const UiLandmark& lm : snapshot.landmarks) {
        if (lm.status == UiLandmarkStatus::Rejected) {
            if (options.show_details) {
                buckets[kRejected].push_back(&lm);
            }
            continue;
        }
        const bool obs_now = lm.is_observed_in_frame(snapshot.frame_index);
        if (lm.status == UiLandmarkStatus::Tentative) {
            buckets[obs_now ? kActiveTentative : kHistTentative].push_back(&lm);
        } else {
            buckets[obs_now ? kActiveConfirmed : kHistConfirmed].push_back(&lm);
        }
    }

    const ImVec2 vehicle_px = viewport.to_screen(snapshot.current_pose.translation);
    for (const UiLandmark* lm : buckets[kRejected]) {
        draw_rejected_landmark(
            draw_list,
            viewport,
            *lm,
            snapshot.frame_index,
            options.show_ellipses,
            ui_config
        );
    }
    for (const UiLandmark* lm : buckets[kHistTentative]) {
        draw_tentative_landmark(
            draw_list,
            viewport,
            *lm,
            vehicle_px,
            false,
            ui_config.ellipse_sigma,
            options.show_ellipses,
            options.show_labels,
            options.show_details
        );
    }
    for (const UiLandmark* lm : buckets[kHistConfirmed]) {
        draw_confirmed_landmark(
            draw_list,
            viewport,
            *lm,
            vehicle_px,
            false,
            ui_config.ellipse_sigma,
            options.show_ellipses,
            options.show_labels,
            options.show_details
        );
    }
    for (const UiLandmark* lm : buckets[kActiveTentative]) {
        draw_tentative_landmark(
            draw_list,
            viewport,
            *lm,
            vehicle_px,
            true,
            ui_config.ellipse_sigma,
            options.show_ellipses,
            options.show_labels,
            options.show_details
        );
    }
    for (const UiLandmark* lm : buckets[kActiveConfirmed]) {
        draw_confirmed_landmark(
            draw_list,
            viewport,
            *lm,
            vehicle_px,
            true,
            ui_config.ellipse_sigma,
            options.show_ellipses,
            options.show_labels,
            options.show_details
        );
    }
}

void draw_raw_odometry_reference(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const std::vector<utils::Position2d>& raw_positions
) {
    if (raw_positions.size() < 2) {
        return;
    }
    const ImU32 ref_col = IM_COL32(150, 165, 190, 95);
    for (size_t i = 1; i < raw_positions.size(); ++i) {
        draw_list->AddLine(
            viewport.to_screen(raw_positions[i - 1]),
            viewport.to_screen(raw_positions[i]),
            ref_col,
            1.2f
        );
    }
}

void draw_speed_colored_trajectory(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const std::vector<UiTrajectoryNode>& trajectory,
    utils::Speed max_color_speed,
    bool show_details
) {
    if (trajectory.empty()) {
        return;
    }

    const float obs_w = std::clamp(0.32f * viewport.px_per_m, 1.5f, 2.8f);
    for (size_t i = 1; i < trajectory.size(); ++i) {
        const UiTrajectoryNode& prev = trajectory[i - 1];
        const UiTrajectoryNode& curr = trajectory[i];

        const ImU32 seg_col = curr.pose_observable
            ? speed_to_color(curr.smoothed_speed, 225, max_color_speed)
            : IM_COL32(160, 165, 175, 135);
        draw_list->AddLine(
            viewport.to_screen(prev.world_from_vehicle.translation),
            viewport.to_screen(curr.world_from_vehicle.translation),
            seg_col,
            curr.pose_observable ? obs_w : std::max(1.1f, obs_w * 0.6f)
        );
    }

    if (show_details) {
        const ImVec2 start_px = viewport.to_screen(trajectory.front().world_from_vehicle.translation);
        draw_list->AddCircleFilled(start_px, 4.0f, IM_COL32(230, 240, 255, 225), 14);
        draw_list->AddText(
            ImVec2(start_px.x + 6.0f, start_px.y - 7.0f),
            IM_COL32(190, 205, 225, 215),
            "START"
        );
    }
}

void draw_world_vehicle_pose(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const geometry::Pose2d& current_pose,
    const Eigen::Matrix3d& current_pose_cov,
    double ellipse_sigma,
    bool show_ellipses
) {
    if (show_ellipses) {
        draw_covariance_ellipse(
            draw_list,
            viewport,
            current_pose.translation,
            current_pose_cov.topLeftCorner<2, 2>(),
            ellipse_sigma,
            IM_COL32(0, 210, 175, 38),
            IM_COL32(80, 255, 220, 190),
            1.4f
        );
    }
    draw_vehicle_marker(draw_list, viewport, current_pose);
}

void handle_canvas_pan_zoom(
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    const WorldViewportTransform& tf,
    GlobalMapDisplayOptions& options
) {
    const float screen_center_x = 0.5f * (canvas_min.x + canvas_max.x);
    const float screen_center_y = 0.5f * (canvas_min.y + canvas_max.y);

    if (ImGui::IsItemHovered()) {
        if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            options.manual_view = false;
            return;
        }

        const float wheel = ImGui::GetIO().MouseWheel;
        if (std::abs(wheel) > 1.0e-4f) {
            const ImVec2 mouse_px = ImGui::GetIO().MousePos;
            const utils::Position2d anchor_w = tf.viewport.to_world(mouse_px);
            const double anchor_x = utils::siValue(utils::x(anchor_w));
            const double anchor_y = utils::siValue(utils::y(anchor_w));

            const float new_s = std::clamp(
                tf.viewport.px_per_m * std::pow(1.15f, wheel),
                MIN_ZOOM_PX_PER_M,
                MAX_ZOOM_PX_PER_M
            );
            const double dx_px = static_cast<double>(mouse_px.x - screen_center_x);
            const double dy_px = static_cast<double>(mouse_px.y - screen_center_y);
            const double inv_s = 1.0 / static_cast<double>(new_s);

            if (tf.viewport.x_right_y_up) {
                options.view_center_x_m = anchor_x - dx_px * inv_s;
                options.view_center_y_m = anchor_y + dy_px * inv_s;
            } else {
                options.view_center_x_m = anchor_x + dy_px * inv_s;
                options.view_center_y_m = anchor_y + dx_px * inv_s;
            }
            options.view_px_per_m = new_s;
            options.manual_view = true;
        }
    }

    if (ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
        const ImVec2 delta = ImGui::GetIO().MouseDelta;
        if (std::abs(delta.x) > 1.0e-4f || std::abs(delta.y) > 1.0e-4f) {
            if (!options.manual_view) {
                options.view_center_x_m = tf.center_x_m;
                options.view_center_y_m = tf.center_y_m;
                options.view_px_per_m = tf.viewport.px_per_m;
                options.manual_view = true;
            }
            const double inv_s = 1.0 / static_cast<double>(options.view_px_per_m);
            if (tf.viewport.x_right_y_up) {
                options.view_center_x_m -= static_cast<double>(delta.x) * inv_s;
                options.view_center_y_m += static_cast<double>(delta.y) * inv_s;
            } else {
                options.view_center_x_m += static_cast<double>(delta.y) * inv_s;
                options.view_center_y_m += static_cast<double>(delta.x) * inv_s;
            }
        }
    }
}

} // namespace

void draw_global_map_panel(
    const char* panel_id,
    const char* title,
    const SlamFrameData& slam_snapshot,
    ImVec2 panel_size,
    GlobalMapDisplayOptions& options,
    const UiConfig& ui_config
) {
    if (ImGui::BeginChild(panel_id, panel_size, ImGuiChildFlags_Borders)) {
        const UiTelemetrySummary& tel = slam_snapshot.telemetry;

        ImGui::TextUnformatted(title);
        ImGui::SameLine(0.0f, 10.0f);
        if (ImGui::SmallButton(options.manual_view ? "Fit*" : "Fit")) {
            options.manual_view = false;
        }
        ImGui::SameLine(0.0f, 4.0f);
        if (ImGui::SmallButton("Rot")) {
            options.auto_orient = false;
            options.manual_x_right_y_up = !options.manual_x_right_y_up;
        }

        draw_wrapping_checkbox("Cones", &options.show_landmarks, 10.0f);
        draw_wrapping_checkbox("Edges", &options.show_track_edges, 8.0f);
        draw_wrapping_checkbox("Smooth", &options.use_spline_boundaries, 8.0f);
        draw_wrapping_checkbox("Spline", &options.show_spline, 8.0f);
        draw_wrapping_checkbox("Path", &options.show_trajectory, 8.0f);
        draw_wrapping_checkbox("Closures", &options.show_closures, 8.0f);
        draw_wrapping_checkbox("Ellipses", &options.show_ellipses, 8.0f);
        draw_wrapping_checkbox("IDs", &options.show_labels, 8.0f);
        draw_wrapping_checkbox("RawChords", &options.show_raw_chords, 8.0f);
        draw_wrapping_checkbox("Details", &options.show_details, 8.0f);

        if (options.show_details) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.72f, 0.78f, 0.86f, 1.0f));
            ImGui::TextWrapped(
                "Graph: %zu poses, %zuC/%zuT/%zuR | %zu+%zu factors, cost %.1f->%.1f (%s)",
                slam_snapshot.optimized_trajectory.size(),
                tel.confirmed_landmarks,
                tel.tentative_landmarks,
                tel.rejected_landmarks,
                tel.slam_cone_factors,
                tel.slam_relative_pose_factors,
                tel.slam_initial_cost,
                tel.slam_final_cost,
                tel.slam_status_label.c_str()
            );
            ImGui::PopStyleColor();
        }
        ImGui::Separator();

        const ImVec2 avail = ImGui::GetContentRegionAvail();
        TelemetryFooterLines footer_lines{};
        float footer_height = compute_compact_telemetry_bar_height();
        if (options.show_details) {
            footer_lines = format_telemetry_footer_lines(slam_snapshot);
            footer_height = compute_telemetry_footer_height(footer_lines, avail.x);
        }
        const ImVec2 map_size(avail.x, std::max(10.0f, avail.y - footer_height));

        if (map_size.x > 10.0f && map_size.y > 10.0f) {
            const ImVec2 canvas_min = ImGui::GetCursorScreenPos();
            const ImVec2 canvas_max(canvas_min.x + map_size.x, canvas_min.y + map_size.y);

            WorldViewportTransform tf = compute_world_viewport(
                canvas_min,
                canvas_max,
                slam_snapshot,
                options,
                ui_config.global_map
            );

            ImGui::InvisibleButton(
                "##GlobalMapCanvas",
                map_size,
                ImGuiButtonFlags_MouseButtonLeft
            );
            handle_canvas_pan_zoom(canvas_min, canvas_max, tf, options);
            if (options.manual_view) {
                tf = compute_world_viewport(
                    canvas_min,
                    canvas_max,
                    slam_snapshot,
                    options,
                    ui_config.global_map
                );
            }

            ImDrawList* draw_list = ImGui::GetWindowDrawList();
            draw_list->PushClipRect(canvas_min, canvas_max, true);

            draw_world_grid(draw_list, canvas_min, canvas_max, tf);

            const bool closure_active = is_closure_correction_overlay_active(
                slam_snapshot,
                ui_config.global_map.closure_overlay_display_frames
            );
            if (options.show_closures && closure_active) {
                draw_before_after_closure_correction_2d(
                    draw_list,
                    tf.viewport,
                    slam_snapshot,
                    ui_config.global_map
                );
            } else if (options.show_details && options.show_trajectory) {
                draw_raw_odometry_reference(
                    draw_list,
                    tf.viewport,
                    slam_snapshot.raw_odometry_positions
                );
            }

            if (options.show_track_edges || options.show_spline) {
                draw_reconstructed_track_and_spline_2d(
                    draw_list,
                    tf.viewport,
                    slam_snapshot.track,
                    options.show_track_edges,
                    options.use_spline_boundaries,
                    options.show_raw_chords,
                    options.show_spline,
                    ui_config.max_rail_segment_length,
                    options.show_details
                );
            }
            if (options.show_landmarks) {
                draw_persistent_landmarks(
                    draw_list,
                    tf.viewport,
                    slam_snapshot,
                    options,
                    ui_config
                );
            }
            if (options.show_closures) {
                draw_loop_closure_overlays_2d(draw_list, tf.viewport, slam_snapshot);
            }
            if (options.show_trajectory) {
                draw_speed_colored_trajectory(
                    draw_list,
                    tf.viewport,
                    slam_snapshot.optimized_trajectory,
                    ui_config.max_color_speed,
                    options.show_details
                );
            }
            draw_world_vehicle_pose(
                draw_list,
                tf.viewport,
                slam_snapshot.current_pose,
                slam_snapshot.current_pose_covariance.matrix,
                ui_config.ellipse_sigma,
                options.show_ellipses
            );

            if (options.show_details) {
                draw_global_map_status_legend(
                    draw_list,
                    canvas_min,
                    canvas_max,
                    slam_snapshot,
                    ui_config.global_map.closure_overlay_display_frames
                );
                if (options.show_trajectory) {
                    draw_speed_color_legend(draw_list, canvas_max, ui_config.max_color_speed);
                }
            }

            draw_list->PopClipRect();
        }

        ImGui::Separator();
        if (options.show_details) {
            draw_telemetry_footer(footer_lines);
        } else {
            draw_compact_telemetry_bar(slam_snapshot);
        }
    }
    ImGui::EndChild();
}

} // namespace ui

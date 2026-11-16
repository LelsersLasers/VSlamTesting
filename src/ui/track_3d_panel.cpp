#include "ui/track_3d_panel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "ui/map_canvas.hpp"

namespace ui {

ChaseViewport::ChaseViewport(
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    const geometry::Pose2d& world_from_vehicle,
    const ChaseCameraConfig& config
) noexcept
    : canvas_min_px(canvas_min),
      canvas_max_px(canvas_max),
      near_clip_m( std::max(0.05, utils::siValue(config.near_clip_z)) ),
      far_clip_m( std::max(this->near_clip_m + 1.0, utils::siValue(config.far_clip_z)) ),
      world_from_veh(world_from_vehicle),
      cam_to_veh(
          config.mount_position,
          config.roll,
          config.pitch,
          config.yaw
      ) {
    const float width = std::max(1.0f, canvas_max.x - canvas_min.x);
    const float height = std::max(1.0f, canvas_max.y - canvas_min.y);
    this->cx_px = canvas_min.x + 0.5f * width;
    this->cy_px = canvas_min.y + 0.5f * height;

    const double half_hfov_rad = std::clamp(
        0.5 * utils::siValue(config.hfov),
        0.10,
        1.45
    );
    this->focal_px = width / static_cast<float>(2.0 * std::tan(half_hfov_rad));

    // Compute the screen Y coordinate of a forward horizontal ground ray $(+X_v, 0, 0)$ at infinity.
    const Eigen::Vector3d forward_ray_cam =
        this->cam_to_veh.vehicle_to_camera_ray(Eigen::Vector3d::UnitX());
    if (forward_ray_cam.z() > 1.0e-3) {
        const float raw_horizon_y =
            this->cy_px +
            this->focal_px * static_cast<float>(forward_ray_cam.y() / forward_ray_cam.z());
        this->horizon_y_px = std::clamp(raw_horizon_y, canvas_min.y, canvas_max.y);
    } else {
        this->horizon_y_px = canvas_min.y + 0.25f * height;
    }
}

utils::Position3d ChaseViewport::world_to_vehicle(
    const utils::Position2d& world_xy,
    utils::Length z
) const noexcept {
    const utils::Position2d local_xy =
        this->world_from_veh.inverse_transform_point(world_xy);
    return utils::pos3d(
        utils::siValue(utils::x(local_xy)),
        utils::siValue(utils::y(local_xy)),
        utils::siValue(z)
    );
}

utils::Position3d ChaseViewport::vehicle_to_camera(
    const utils::Position3d& point_veh
) const noexcept {
    return this->cam_to_veh.vehicle_to_camera_point(point_veh);
}

utils::Position3d ChaseViewport::world_to_camera(
    const utils::Position2d& world_xy,
    utils::Length z
) const noexcept {
    return this->vehicle_to_camera(this->world_to_vehicle(world_xy, z));
}

std::optional<ImVec2> ChaseViewport::project_camera_point(
    const utils::Position3d& point_cam
) const noexcept {
    const Eigen::Vector3d p_c = utils::siValue(point_cam);
    if (!p_c.allFinite() || p_c.z() < this->near_clip_m) {
        return std::nullopt;
    }

    const float u = this->cx_px + this->focal_px * static_cast<float>(p_c.x() / p_c.z());
    const float v = this->cy_px + this->focal_px * static_cast<float>(p_c.y() / p_c.z());
    return ImVec2(u, v);
}

std::optional<ImVec2> ChaseViewport::project_vehicle_point(
    const utils::Position3d& point_veh
) const noexcept {
    return this->project_camera_point(this->vehicle_to_camera(point_veh));
}

std::optional<ImVec2> ChaseViewport::project_world_point(
    const utils::Position2d& world_xy,
    utils::Length z
) const noexcept {
    return this->project_camera_point(this->world_to_camera(world_xy, z));
}

std::optional<std::pair<ImVec2, ImVec2>> ChaseViewport::clip_and_project_camera_segment(
    const utils::Position3d& a_cam,
    const utils::Position3d& b_cam
) const noexcept {
    Eigen::Vector3d p0 = utils::siValue(a_cam);
    Eigen::Vector3d p1 = utils::siValue(b_cam);
    if (!p0.allFinite() || !p1.allFinite()) {
        return std::nullopt;
    }

    // Reject segments completely behind the near plane or beyond the far plane.
    if ((p0.z() < this->near_clip_m && p1.z() < this->near_clip_m) ||
        (p0.z() > this->far_clip_m && p1.z() > this->far_clip_m)) {
        return std::nullopt;
    }

    // Clip against $Z_c \ge z_{\text{near}}$.
    if (p0.z() < this->near_clip_m) {
        const double t = (this->near_clip_m - p0.z()) / (p1.z() - p0.z());
        p0 = p0 + t * (p1 - p0);
        p0.z() = this->near_clip_m;
    } else if (p1.z() < this->near_clip_m) {
        const double t = (this->near_clip_m - p1.z()) / (p0.z() - p1.z());
        p1 = p1 + t * (p0 - p1);
        p1.z() = this->near_clip_m;
    }

    // Clip against $Z_c \le z_{\text{far}}$.
    if (p0.z() > this->far_clip_m) {
        const double t = (this->far_clip_m - p0.z()) / (p1.z() - p0.z());
        p0 = p0 + t * (p1 - p0);
        p0.z() = this->far_clip_m;
    } else if (p1.z() > this->far_clip_m) {
        const double t = (this->far_clip_m - p1.z()) / (p0.z() - p1.z());
        p1 = p1 + t * (p0 - p1);
        p1.z() = this->far_clip_m;
    }

    const auto s0 = this->project_camera_point(utils::pos3d(p0));
    const auto s1 = this->project_camera_point(utils::pos3d(p1));
    if (!s0.has_value() || !s1.has_value()) {
        return std::nullopt;
    }
    return std::pair<ImVec2, ImVec2>{*s0, *s1};
}

std::optional<std::pair<ImVec2, ImVec2>> ChaseViewport::clip_and_project_vehicle_segment(
    const utils::Position3d& a_veh,
    const utils::Position3d& b_veh
) const noexcept {
    return this->clip_and_project_camera_segment(
        this->vehicle_to_camera(a_veh),
        this->vehicle_to_camera(b_veh)
    );
}

namespace {

// Interactive toggle state for the 3D track panel.
struct Track3dDisplayOptions {
    bool show_global_cones{true};
    bool show_local_cones{true};
    bool show_ellipses{true};
    bool show_track{true};
    bool show_labels{false};
};

// Scales an RGB triplet by a brightness multiplier $b \in [0, 1.5]$ and packs into ImU32.
[[nodiscard]] ImU32 scale_rgb(
    perception::RgbColor rgb,
    double brightness,
    uint8_t alpha = 255
) noexcept {
    const auto clamp_ch = [](double v) -> uint8_t {
        return static_cast<uint8_t>(std::lround(std::clamp(v, 0.0, 255.0)));
    };
    return IM_COL32(
        clamp_ch(static_cast<double>(rgb.r) * brightness),
        clamp_ch(static_cast<double>(rgb.g) * brightness),
        clamp_ch(static_cast<double>(rgb.b) * brightness),
        alpha
    );
}

// Clips a closed 3D polygon in camera coordinates against $Z_c \ge z_{\text{near}}$ (Sutherland-Hodgman),
// projects vertices to screen space, and renders both its translucent fill and outline.
void draw_clipped_camera_polygon(
    ImDrawList* draw_list,
    const ChaseViewport& viewport,
    const std::vector<Eigen::Vector3d>& poly_cam,
    ImU32 fill_col,
    ImU32 stroke_col,
    float stroke_width
) {
    if (poly_cam.size() < 3) {
        return;
    }

    const double z_near = viewport.near_z_m();
    const double z_far = viewport.far_z_m();

    // Reject if the entire polygon lies beyond the far plane.
    bool any_within_far = false;
    for (const Eigen::Vector3d& p : poly_cam) {
        if (p.z() <= z_far) {
            any_within_far = true;
            break;
        }
    }
    if (!any_within_far) {
        return;
    }

    // Sutherland-Hodgman clip against $Z_c \ge z_{\text{near}}$.
    std::vector<Eigen::Vector3d> clipped;
    clipped.reserve(poly_cam.size() + 4);
    for (size_t i = 0; i < poly_cam.size(); ++i) {
        const Eigen::Vector3d& curr = poly_cam[i];
        const Eigen::Vector3d& prev = poly_cam[(i + poly_cam.size() - 1) % poly_cam.size()];
        const bool curr_in = (curr.z() >= z_near);
        const bool prev_in = (prev.z() >= z_near);

        if (curr_in != prev_in) {
            const double t = (z_near - prev.z()) / (curr.z() - prev.z());
            Eigen::Vector3d inter = prev + t * (curr - prev);
            inter.z() = z_near;
            clipped.push_back(inter);
        }
        if (curr_in) {
            clipped.push_back(curr);
        }
    }

    if (clipped.size() < 3) {
        return;
    }

    std::vector<ImVec2> screen_pts;
    screen_pts.reserve(clipped.size());
    ImVec2 centroid(0.0f, 0.0f);
    for (const Eigen::Vector3d& pt_c : clipped) {
        const auto proj = viewport.project_camera_point(utils::pos3d(pt_c));
        if (!proj.has_value()) {
            return;
        }
        screen_pts.push_back(*proj);
        centroid.x += proj->x;
        centroid.y += proj->y;
    }
    centroid.x /= static_cast<float>(screen_pts.size());
    centroid.y /= static_cast<float>(screen_pts.size());

    // Render filled interior using a triangle fan from centroid so clipped polygons fill cleanly.
    if ((fill_col >> IM_COL32_A_SHIFT) > 0) {
        for (size_t i = 0; i < screen_pts.size(); ++i) {
            const ImVec2& p0 = screen_pts[i];
            const ImVec2& p1 = screen_pts[(i + 1) % screen_pts.size()];
            draw_list->AddTriangleFilled(centroid, p0, p1, fill_col);
        }
    }

    if ((stroke_col >> IM_COL32_A_SHIFT) > 0 && stroke_width > 0.0f) {
        draw_list->AddPolyline(
            screen_pts.data(),
            static_cast<int32_t>(screen_pts.size()),
            stroke_col,
            ImDrawFlags_Closed,
            stroke_width
        );
    }
}

// Draws the dark sky band, atmospheric horizon gradient, and ground plane background.
void draw_sky_and_ground_background(
    ImDrawList* draw_list,
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    const ChaseViewport& viewport
) {
    const float horizon_y = viewport.horizon_screen_y();

    // Sky upper background.
    draw_list->AddRectFilled(
        canvas_min,
        ImVec2(canvas_max.x, horizon_y),
        IM_COL32(7, 9, 14, 255)
    );

    // Subtle atmospheric horizon glow bands matching the reference 3D view.
    const float glow_top = std::max(canvas_min.y, horizon_y - 26.0f);
    const float glow_bottom = std::min(canvas_max.y, horizon_y + 34.0f);
    draw_list->AddRectFilledMultiColor(
        ImVec2(canvas_min.x, glow_top),
        ImVec2(canvas_max.x, horizon_y),
        IM_COL32(7, 9, 14, 255),
        IM_COL32(7, 9, 14, 255),
        IM_COL32(18, 34, 54, 255),
        IM_COL32(18, 34, 54, 255)
    );
    draw_list->AddRectFilledMultiColor(
        ImVec2(canvas_min.x, horizon_y),
        ImVec2(canvas_max.x, glow_bottom),
        IM_COL32(18, 34, 54, 255),
        IM_COL32(18, 34, 54, 255),
        IM_COL32(10, 13, 20, 255),
        IM_COL32(10, 13, 20, 255)
    );

    // Ground plane below the horizon glow.
    if (glow_bottom < canvas_max.y) {
        draw_list->AddRectFilled(
            ImVec2(canvas_min.x, glow_bottom),
            canvas_max,
            IM_COL32(10, 13, 20, 255)
        );
    }
}

// Draws a world-fixed metric grid on $Z_w = 0$ around the vehicle's current world position,
// with distance-based alpha attenuation toward the horizon.
void draw_world_ground_grid(
    ImDrawList* draw_list,
    const ChaseViewport& viewport,
    const geometry::Pose2d& current_pose
) {
    const double step_m = utils::siValue(TRACK_3D_GRID_STEP);
    const double half_span_m = utils::siValue(TRACK_3D_GRID_HALF_SPAN);
    const double veh_x_m = utils::siValue(current_pose.x());
    const double veh_y_m = utils::siValue(current_pose.y());

    const double min_x_m = std::floor((veh_x_m - half_span_m) / step_m) * step_m;
    const double max_x_m = std::ceil((veh_x_m + half_span_m) / step_m) * step_m;
    const double min_y_m = std::floor((veh_y_m - half_span_m) / step_m) * step_m;
    const double max_y_m = std::ceil((veh_y_m + half_span_m) / step_m) * step_m;

    auto draw_faded_grid_segment = [&](const utils::Position2d& w0,
                                       const utils::Position2d& w1,
                                       bool is_origin_axis) {
        const utils::Position3d c0 = viewport.world_to_camera(w0);
        const utils::Position3d c1 = viewport.world_to_camera(w1);
        const auto seg = viewport.clip_and_project_camera_segment(c0, c1);
        if (!seg.has_value()) {
            return;
        }

        const double mean_z = 0.5 * (
            std::max(0.0, utils::siValue(utils::z(c0))) +
            std::max(0.0, utils::siValue(utils::z(c1)))
        );
        const double fade = std::clamp(
            1.0 - (mean_z / viewport.far_z_m()),
            0.12,
            1.0
        );
        const auto alpha = static_cast<uint8_t>(
            std::lround((is_origin_axis ? 155.0 : 95.0) * fade)
        );
        const ImU32 col = is_origin_axis
            ? IM_COL32(72, 96, 128, alpha)
            : IM_COL32(38, 48, 66, alpha);
        draw_list->AddLine(seg->first, seg->second, col, is_origin_axis ? 1.4f : 1.0f);
    };

    // Subdivide grid lines into 4m chunks so depth fading is smooth from foreground to horizon.
    constexpr double chunk_m = 4.0;
    for (double x_m = min_x_m; x_m <= max_x_m + 1.0e-3; x_m += step_m) {
        const bool is_origin = (std::abs(x_m) < 1.0e-3);
        for (double y_m = min_y_m; y_m < max_y_m - 1.0e-3; y_m += chunk_m) {
            const double y_next = std::min(max_y_m, y_m + chunk_m);
            draw_faded_grid_segment(
                utils::pos2d(x_m, y_m),
                utils::pos2d(x_m, y_next),
                is_origin
            );
        }
    }

    for (double y_m = min_y_m; y_m <= max_y_m + 1.0e-3; y_m += step_m) {
        const bool is_origin = (std::abs(y_m) < 1.0e-3);
        for (double x_m = min_x_m; x_m < max_x_m - 1.0e-3; x_m += chunk_m) {
            const double x_next = std::min(max_x_m, x_m + chunk_m);
            draw_faded_grid_segment(
                utils::pos2d(x_m, y_m),
                utils::pos2d(x_next, y_m),
                is_origin
            );
        }
    }
}

// Draws a $k_\sigma$ 2D covariance ellipse defined in the world frame $\mathcal{F}_w$ onto the ground plane $Z_w = 0$.
void draw_world_ground_ellipse(
    ImDrawList* draw_list,
    const ChaseViewport& viewport,
    const utils::Position2d& center_world,
    const Eigen::Matrix2d& cov_world_m2,
    double sigma_scale,
    ImU32 fill_col,
    ImU32 stroke_col,
    float stroke_width
) {
    const auto pts_world = sample_covariance_ellipse_points(
        center_world,
        cov_world_m2,
        sigma_scale
    );
    if (!pts_world.has_value()) {
        return;
    }

    std::vector<Eigen::Vector3d> poly_cam;
    poly_cam.reserve(pts_world->size());
    for (const utils::Position2d& pt_w : *pts_world) {
        poly_cam.push_back(utils::siValue(viewport.world_to_camera(pt_w)));
    }
    draw_clipped_camera_polygon(
        draw_list,
        viewport,
        poly_cam,
        fill_col,
        stroke_col,
        stroke_width
    );
}

// Draws a $k_\sigma$ 2D covariance ellipse defined in the vehicle frame $\mathcal{F}_v$ onto the ground plane $Z_v = 0$.
void draw_vehicle_ground_ellipse(
    ImDrawList* draw_list,
    const ChaseViewport& viewport,
    const utils::Position2d& center_veh,
    const Eigen::Matrix2d& cov_veh_m2,
    double sigma_scale,
    ImU32 fill_col,
    ImU32 stroke_col,
    float stroke_width
) {
    const auto pts_veh = sample_covariance_ellipse_points(
        center_veh,
        cov_veh_m2,
        sigma_scale
    );
    if (!pts_veh.has_value()) {
        return;
    }

    std::vector<Eigen::Vector3d> poly_cam;
    poly_cam.reserve(pts_veh->size());
    for (const utils::Position2d& pt_v : *pts_veh) {
        const utils::Position3d pt3_v = utils::pos3d(
            utils::siValue(utils::x(pt_v)),
            utils::siValue(utils::y(pt_v)),
            0.0
        );
        poly_cam.push_back(utils::siValue(viewport.vehicle_to_camera(pt3_v)));
    }
    draw_clipped_camera_polygon(
        draw_list,
        viewport,
        poly_cam,
        fill_col,
        stroke_col,
        stroke_width
    );
}

// Draws ground-plane $2\sigma$ uncertainty ellipses for the ego vehicle pose, global landmarks, and local tracks.
void draw_all_uncertainty_ellipses(
    ImDrawList* draw_list,
    const ChaseViewport& viewport,
    const std::vector<tracking::ConeTrack>& local_tracks,
    const SlamSnapshot& slam_snapshot,
    const Track3dDisplayOptions& options
) {
    if (!options.show_ellipses) {
        return;
    }

    // 1. Ego vehicle translational pose covariance ellipse on $Z_w = 0$.
    draw_world_ground_ellipse(
        draw_list,
        viewport,
        slam_snapshot.odometry.current_pose.translation,
        slam_snapshot.odometry.current_pose_covariance.topLeftCorner<2, 2>(),
        TRACK_3D_ELLIPSE_SIGMA,
        IM_COL32(30, 225, 95, 38),
        IM_COL32(95, 255, 145, 195),
        1.5f
    );

    // 2. Global landmarks' marginal covariance ellipses (and latest observation covariance when observed now).
    if (options.show_global_cones) {
        for (const UiLandmark& lm : slam_snapshot.landmarks) {
            if (!lm.is_active()) {
                continue;
            }
            const bool observed_now = lm.is_observed_in_frame(slam_snapshot.frame_index);
            const bool is_confirmed = (lm.status == mapping::LandmarkStatus::Confirmed);

            if (observed_now && is_confirmed) {
                draw_world_ground_ellipse(
                    draw_list,
                    viewport,
                    lm.position,
                    utils::siValue(lm.latest_observation_covariance),
                    TRACK_3D_ELLIPSE_SIGMA,
                    IM_COL32(0, 0, 0, 0),
                    cone_color_to_imgui(lm.color, 85),
                    1.0f
                );
            }

            const uint8_t fill_a = is_confirmed
                ? (observed_now ? 62 : 34)
                : (observed_now ? 36 : 18);
            const uint8_t stroke_a = is_confirmed
                ? (observed_now ? 240 : 155)
                : (observed_now ? 185 : 110);
            draw_world_ground_ellipse(
                draw_list,
                viewport,
                lm.position,
                utils::siValue(lm.marginal_covariance),
                TRACK_3D_ELLIPSE_SIGMA,
                cone_color_to_imgui(lm.color, fill_a),
                cone_color_to_imgui(lm.color, stroke_a),
                observed_now ? 1.8f : 1.2f
            );
        }
    }

    // 3. Local cone tracks' observation covariance ellipses on $Z_v = 0$.
    if (options.show_local_cones) {
        for (const tracking::ConeTrack& track : local_tracks) {
            if (track.missed_frames > TRACK_3D_MAX_COASTING_FRAMES) {
                continue;
            }
            const bool is_confirmed = (track.state == tracking::TrackState::Confirmed);
            const uint8_t fill_a = (track.missed_frames > 0) ? 16 : (is_confirmed ? 38 : 22);
            const uint8_t stroke_a = (track.missed_frames > 0) ? 105 : (is_confirmed ? 210 : 145);
            draw_vehicle_ground_ellipse(
                draw_list,
                viewport,
                track.position,
                utils::siValue(track.position_covariance()),
                TRACK_3D_ELLIPSE_SIGMA,
                cone_color_to_imgui(track.color, fill_a),
                IM_COL32(95, 235, 255, stroke_a),
                is_confirmed ? 1.5f : 1.0f
            );
        }
    }
}

// Draws the raw odometry reference path and the SLAM-optimized trajectory on the ground plane $Z_w = 0$.
void draw_3d_trajectories(
    ImDrawList* draw_list,
    const ChaseViewport& viewport,
    const SlamSnapshot& slam_snapshot
) {
    // 1. Faint raw dead-reckoned odometry path on $Z_w = 0$.
    if (slam_snapshot.raw_odometry_positions.size() >= 2) {
        const ImU32 raw_col = IM_COL32(140, 155, 180, 90);
        for (size_t i = 1; i < slam_snapshot.raw_odometry_positions.size(); ++i) {
            const utils::Position3d c0 = viewport.world_to_camera(
                slam_snapshot.raw_odometry_positions[i - 1]
            );
            const utils::Position3d c1 = viewport.world_to_camera(
                slam_snapshot.raw_odometry_positions[i]
            );
            const auto seg = viewport.clip_and_project_camera_segment(c0, c1);
            if (seg.has_value()) {
                draw_list->AddLine(seg->first, seg->second, raw_col, 1.3f);
            }
        }
    }

    // 2. SLAM-optimized trajectory path: render both the speed-colored trace and a primary red track ribbon
    // (offset laterally by -0.08m in vehicle/path coordinates, matching the reference 3D view).
    const std::vector<UiTrajectoryNode>& traj = slam_snapshot.optimized_trajectory;
    if (traj.size() >= 2) {
        for (size_t i = 1; i < traj.size(); ++i) {
            const UiTrajectoryNode& prev = traj[i - 1];
            const UiTrajectoryNode& curr = traj[i];

            const utils::Position2d p0_w = prev.world_from_vehicle.translation;
            const utils::Position2d p1_w = curr.world_from_vehicle.translation;
            const auto seg_speed = viewport.clip_and_project_camera_segment(
                viewport.world_to_camera(p0_w, utils::length(0.01)),
                viewport.world_to_camera(p1_w, utils::length(0.01))
            );
            if (seg_speed.has_value()) {
                const ImU32 speed_col = curr.pose_observable
                    ? speed_to_color(curr.smoothed_speed, 235)
                    : IM_COL32(155, 165, 180, 150);
                draw_list->AddLine(
                    seg_speed->first,
                    seg_speed->second,
                    speed_col,
                    curr.pose_observable ? 2.6f : 1.5f
                );
            }

            // Primary bright red trajectory ribbon alongside the speed-colored trace.
            const utils::Position2d r0_w =
                prev.world_from_vehicle.transform_point(utils::pos2d(0.0, -0.09));
            const utils::Position2d r1_w =
                curr.world_from_vehicle.transform_point(utils::pos2d(0.0, -0.09));
            const auto seg_red = viewport.clip_and_project_camera_segment(
                viewport.world_to_camera(r0_w, utils::length(0.015)),
                viewport.world_to_camera(r1_w, utils::length(0.015))
            );
            if (seg_red.has_value()) {
                draw_list->AddLine(
                    seg_red->first,
                    seg_red->second,
                    IM_COL32(245, 25, 25, 245),
                    3.2f
                );
            }
        }
    }

    // 3. Active loop-closure correspondence rays on $Z_w = 0$.
    const utils::Position2d veh_w = slam_snapshot.odometry.current_pose.translation;
    for (const loop_closure::VerifiedLandmarkCorrespondence& corr :
         slam_snapshot.loop_closure.active_correspondences) {
        const auto ray = viewport.clip_and_project_camera_segment(
            viewport.world_to_camera(veh_w, utils::length(0.02)),
            viewport.world_to_camera(corr.world_landmark_position, utils::length(0.02))
        );
        if (ray.has_value()) {
            draw_list->AddLine(ray->first, ray->second, IM_COL32(55, 255, 160, 155), 1.6f);
        }
    }
}

// Draws the reconstructed track cross-track gates, Left (Blue) and Right (Yellow) boundaries,
// discrete centerline, and fitted cubic spline on the 3D ground plane beneath the 3D cone meshes.
void draw_3d_reconstructed_track(
    ImDrawList* draw_list,
    const ChaseViewport& viewport,
    const SlamSnapshot& slam_snapshot,
    const Track3dDisplayOptions& options
) {
    const planning::TrackReconstructionResult& recon = slam_snapshot.track_reconstruction;
    if (!options.show_track || !recon.has_valid_spline()) {
        return;
    }

    auto draw_world_ground_segment = [&](const utils::Position2d& w0,
                                         const utils::Position2d& w1,
                                         utils::Length z_offset,
                                         perception::RgbColor rgb,
                                         uint8_t base_alpha,
                                         float width_px) {
        const utils::Position3d c0 = viewport.world_to_camera(w0, z_offset);
        const utils::Position3d c1 = viewport.world_to_camera(w1, z_offset);
        const auto seg = viewport.clip_and_project_camera_segment(c0, c1);
        if (!seg.has_value()) {
            return;
        }
        const double mean_z = 0.5 * (
            std::max(0.0, utils::siValue(utils::z(c0))) +
            std::max(0.0, utils::siValue(utils::z(c1)))
        );
        const double fade = std::clamp(
            1.0 - 0.65 * (mean_z / viewport.far_z_m()),
            0.25,
            1.0
        );
        const auto alpha = static_cast<uint8_t>(
            std::lround(static_cast<double>(base_alpha) * fade)
        );
        draw_list->AddLine(
            seg->first,
            seg->second,
            IM_COL32(rgb.r, rgb.g, rgb.b, alpha),
            width_px
        );
    };

    // 1. Subtle cross-track gate rungs on $Z_w = 0.005\text{ m}$.
    for (const planning::CenterlineWaypoint& wp : recon.selected_waypoints) {
        if (wp.left_cone_position.has_value() && wp.right_cone_position.has_value()) {
            draw_world_ground_segment(
                *wp.left_cone_position,
                *wp.right_cone_position,
                utils::length(0.005),
                perception::RgbColor{125, 160, 200},
                85,
                1.1f
            );
        }
    }

    // 2. Ordered Left (Blue) and Right (Yellow) 3D ground boundary polylines on $Z_w = 0.015\text{ m}$.
    auto draw_3d_boundary_rail = [&](const std::vector<planning::BoundaryCone>& boundary,
                                     perception::RgbColor rgb) {
        if (boundary.size() < 2) {
            return;
        }
        constexpr utils::Length max_rail_segment_length = utils::length(11.0);
        for (size_t i = 1; i < boundary.size(); ++i) {
            if (utils::distance(boundary[i - 1].position, boundary[i].position) >
                max_rail_segment_length) {
                continue;
            }
            draw_world_ground_segment(
                boundary[i - 1].position,
                boundary[i].position,
                utils::length(0.015),
                rgb,
                225,
                2.4f
            );
        }
        if (recon.is_closed_loop &&
            boundary.size() >= 3 &&
            utils::distance(boundary.back().position, boundary.front().position) <=
                max_rail_segment_length) {
            draw_world_ground_segment(
                boundary.back().position,
                boundary.front().position,
                utils::length(0.015),
                rgb,
                225,
                2.4f
            );
        }
    };

    draw_3d_boundary_rail(
        recon.left_boundary,
        perception::cone_color_to_rgb(perception::ConeColor::Blue)
    );
    draw_3d_boundary_rail(
        recon.right_boundary,
        perception::cone_color_to_rgb(perception::ConeColor::Yellow)
    );

    // 3. Discrete centerline polyline on $Z_w = 0.018\text{ m}$.
    if (recon.centerline_points.size() >= 2) {
        constexpr perception::RgbColor center_rgb{185, 220, 245};
        for (size_t i = 1; i < recon.centerline_points.size(); ++i) {
            draw_world_ground_segment(
                recon.centerline_points[i - 1],
                recon.centerline_points[i],
                utils::length(0.018),
                center_rgb,
                115,
                1.3f
            );
        }
        if (recon.is_closed_loop && recon.centerline_points.size() >= 3) {
            draw_world_ground_segment(
                recon.centerline_points.back(),
                recon.centerline_points.front(),
                utils::length(0.018),
                center_rgb,
                115,
                1.3f
            );
        }
    }

    // 4. Smooth fitted cubic spline and directional heading chevrons on $Z_w = 0.022\text{ m}$.
    const std::vector<planning::SplineSamplePoint>& samples = recon.spline.samples;
    if (samples.size() >= 2) {
        const perception::RgbColor spline_rgb = recon.is_closed_loop
            ? perception::RgbColor{80, 255, 190}
            : perception::RgbColor{140, 235, 255};
        const float spline_w = recon.is_closed_loop ? 2.8f : 2.3f;

        for (size_t i = 1; i < samples.size(); ++i) {
            draw_world_ground_segment(
                samples[i - 1].position,
                samples[i].position,
                utils::length(0.022),
                spline_rgb,
                240,
                spline_w
            );
        }

        double next_chevron_s_m = 2.5;
        constexpr double chevron_step_m = 4.5;
        for (const planning::SplineSamplePoint& sp : samples) {
            const double s_m = utils::siValue(sp.arc_length);
            if (s_m + 1.0e-3 < next_chevron_s_m) {
                continue;
            }
            next_chevron_s_m = s_m + chevron_step_m;

            const double psi = utils::siValue(sp.heading);
            const Eigen::Vector2d fwd(std::cos(psi), std::sin(psi));
            const Eigen::Vector2d left(-fwd.y(), fwd.x());
            const Eigen::Vector2d center_m = utils::siValue(sp.position);
            const utils::Position2d tip = utils::pos2d(center_m + 0.48 * fwd);
            const utils::Position2d wing_l = utils::pos2d(center_m - 0.35 * fwd + 0.34 * left);
            const utils::Position2d wing_r = utils::pos2d(center_m - 0.35 * fwd - 0.34 * left);

            draw_world_ground_segment(
                wing_l,
                tip,
                utils::length(0.024),
                spline_rgb,
                245,
                2.0f
            );
            draw_world_ground_segment(
                wing_r,
                tip,
                utils::length(0.024),
                spline_rgb,
                245,
                2.0f
            );
        }
    }
}

// 8-vertex 3D tapered hexahedron (box/frustum/wedge) in the vehicle frame $\mathcal{F}_v$.
// Bottom vertices 0..3: $(+x, -y), (+x, +y), (-x, +y), (-x, -y)$ at $z_{\text{bottom}}$.
// Top vertices    4..7: $(+x, -y), (+x, +y), (-x, +y), (-x, -y)$ at $z_{\text{top}}$.
struct SolidMesh3d {
    std::array<utils::Position3d, 8> vertices_veh{};
    perception::RgbColor base_rgb{200, 200, 200};
    uint8_t face_alpha{255};
    ImU32 edge_color{IM_COL32(255, 255, 255, 200)};
    float edge_width{1.2f};
    bool has_base_highlight_ring{false};
    ImU32 base_ring_color{IM_COL32(120, 245, 255, 220)};
    std::string label{};
    ImU32 label_color{IM_COL32(235, 242, 252, 235)};
    double camera_depth_m{0.0};
};

// Projects and draws a single SolidMesh3d with painter-sorted quad faces and directional shading.
void draw_solid_mesh_3d(
    ImDrawList* draw_list,
    const ChaseViewport& viewport,
    const SolidMesh3d& mesh,
    bool show_labels
) {
    std::array<Eigen::Vector3d, 8> cam_pts{};
    std::array<ImVec2, 8> screen_pts{};
    for (size_t i = 0; i < 8; ++i) {
        const utils::Position3d pt_c = viewport.vehicle_to_camera(mesh.vertices_veh[i]);
        cam_pts[i] = utils::siValue(pt_c);
        if (cam_pts[i].z() < viewport.near_z_m() || cam_pts[i].z() > viewport.far_z_m()) {
            return;
        }
        const auto proj = viewport.project_camera_point(pt_c);
        if (!proj.has_value()) {
            return;
        }
        screen_pts[i] = *proj;
    }

    // Optional ground highlight ring around the base quad (for actively observed landmarks or local tracks).
    if (mesh.has_base_highlight_ring) {
        const std::array<ImVec2, 4> base_quad = {
            screen_pts[0], screen_pts[1], screen_pts[2], screen_pts[3]
        };
        draw_list->AddPolyline(
            base_quad.data(),
            4,
            mesh.base_ring_color,
            ImDrawFlags_Closed,
            2.0f
        );
    }

    // 5 visible faces of an upright ground-resting hexahedron (front, back, right, left, top)
    // with directional brightness multipliers so 3D form is immediately legible.
    struct QuadFace {
        std::array<size_t, 4> idx;
        double brightness;
        double centroid_dist_sq;
    };

    std::array<QuadFace, 5> faces = {{
        {{0, 1, 5, 4}, 0.82, 0.0}, // Front (+X)
        {{2, 3, 7, 6}, 0.90, 0.0}, // Rear  (-X, facing chase camera)
        {{3, 0, 4, 7}, 0.74, 0.0}, // Right (-Y)
        {{1, 2, 6, 5}, 0.78, 0.0}, // Left  (+Y)
        {{4, 5, 6, 7}, 1.08, 0.0}  // Top   (+Z)
    }};

    for (QuadFace& face : faces) {
        const Eigen::Vector3d centroid = 0.25 * (
            cam_pts[face.idx[0]] +
            cam_pts[face.idx[1]] +
            cam_pts[face.idx[2]] +
            cam_pts[face.idx[3]]
        );
        face.centroid_dist_sq = centroid.squaredNorm();
    }

    // Sort faces back-to-front by distance from camera optical center.
    std::ranges::sort(faces, [](const QuadFace& a, const QuadFace& b) {
        return a.centroid_dist_sq > b.centroid_dist_sq;
    });

    for (const QuadFace& face : faces) {
        const ImVec2& p0 = screen_pts[face.idx[0]];
        const ImVec2& p1 = screen_pts[face.idx[1]];
        const ImVec2& p2 = screen_pts[face.idx[2]];
        const ImVec2& p3 = screen_pts[face.idx[3]];

        if (mesh.face_alpha > 0) {
            const ImU32 fill_col = scale_rgb(
                mesh.base_rgb,
                face.brightness,
                mesh.face_alpha
            );
            draw_list->AddQuadFilled(p0, p1, p2, p3, fill_col);
        }

        if ((mesh.edge_color >> IM_COL32_A_SHIFT) > 0 && mesh.edge_width > 0.0f) {
            const std::array<ImVec2, 4> quad_pts = {p0, p1, p2, p3};
            draw_list->AddPolyline(
                quad_pts.data(),
                4,
                mesh.edge_color,
                ImDrawFlags_Closed,
                mesh.edge_width
            );
        }
    }

    if (show_labels && !mesh.label.empty() && mesh.camera_depth_m <= 28.0) {
        const ImVec2 top_center(
            0.25f * (screen_pts[4].x + screen_pts[5].x + screen_pts[6].x + screen_pts[7].x),
            0.25f * (screen_pts[4].y + screen_pts[5].y + screen_pts[6].y + screen_pts[7].y)
        );
        draw_list->AddText(
            ImVec2(top_center.x + 5.0f, top_center.y - 14.0f),
            mesh.label_color,
            mesh.label.c_str()
        );
    }
}

// Constructs the 3D ego car block/wedge in $\mathcal{F}_v$ centered at $(0, 0, 0)$.
[[nodiscard]] SolidMesh3d build_ego_car_mesh(const ChaseViewport& viewport) noexcept {
    constexpr double x_front =  1.20;
    constexpr double x_rear  = -0.60;
    constexpr double y_half  =  0.46;
    constexpr double z_base  =  0.02;
    constexpr double z_front =  0.40;
    constexpr double z_rear  =  0.52;

    const utils::Position3d center_cam =
        viewport.vehicle_to_camera(utils::pos3d(0.30, 0.0, 0.25));

    return SolidMesh3d{
        .vertices_veh = {
            utils::pos3d(x_front, -y_half, z_base),
            utils::pos3d(x_front,  y_half, z_base),
            utils::pos3d(x_rear,   y_half, z_base),
            utils::pos3d(x_rear,  -y_half, z_base),
            utils::pos3d(x_front, -y_half * 0.88, z_front),
            utils::pos3d(x_front,  y_half * 0.88, z_front),
            utils::pos3d(x_rear,   y_half, z_rear),
            utils::pos3d(x_rear,  -y_half, z_rear)
        },
        .base_rgb = perception::RgbColor{25, 225, 45},
        .face_alpha = 245,
        .edge_color = IM_COL32(135, 255, 150, 230),
        .edge_width = 1.4f,
        .has_base_highlight_ring = false,
        .base_ring_color = 0,
        .label = {},
        .label_color = 0,
        .camera_depth_m = utils::siValue(utils::z(center_cam))
    };
}

// Constructs a 3D cone frustum/block in $\mathcal{F}_v$ around a vehicle-frame ground position $(X_v, Y_v)$.
[[nodiscard]] SolidMesh3d build_cone_mesh(
    const ChaseViewport& viewport,
    const utils::Position2d& pos_veh,
    perception::ConeColor color,
    uint8_t face_alpha,
    ImU32 edge_color,
    float edge_width,
    bool has_base_ring,
    ImU32 base_ring_color,
    std::string label,
    ImU32 label_color
) noexcept {
    const double cx = utils::siValue(utils::x(pos_veh));
    const double cy = utils::siValue(utils::y(pos_veh));
    const double base_half =
        TRACK_3D_CONE_VISUAL_SCALE * utils::siValue(perception::cone_base_radius(color));
    const double top_half = 0.72 * base_half;
    const double height =
        TRACK_3D_CONE_VISUAL_SCALE * utils::siValue(perception::cone_height(color));

    const utils::Position3d center_cam =
        viewport.vehicle_to_camera(utils::pos3d(cx, cy, 0.5 * height));

    return SolidMesh3d{
        .vertices_veh = {
            utils::pos3d(cx + base_half, cy - base_half, 0.0),
            utils::pos3d(cx + base_half, cy + base_half, 0.0),
            utils::pos3d(cx - base_half, cy + base_half, 0.0),
            utils::pos3d(cx - base_half, cy - base_half, 0.0),
            utils::pos3d(cx + top_half,  cy - top_half,  height),
            utils::pos3d(cx + top_half,  cy + top_half,  height),
            utils::pos3d(cx - top_half,  cy + top_half,  height),
            utils::pos3d(cx - top_half,  cy - top_half,  height)
        },
        .base_rgb = perception::cone_color_to_rgb(color),
        .face_alpha = face_alpha,
        .edge_color = edge_color,
        .edge_width = edge_width,
        .has_base_highlight_ring = has_base_ring,
        .base_ring_color = base_ring_color,
        .label = std::move(label),
        .label_color = label_color,
        .camera_depth_m = utils::siValue(utils::z(center_cam))
    };
}

// Collects all visible 3D global landmarks, local cone tracks, and the ego car,
// sorts them back-to-front by camera depth $Z_c$, and renders them.
void draw_3d_cones_and_car(
    ImDrawList* draw_list,
    const ChaseViewport& viewport,
    const std::vector<tracking::ConeTrack>& local_tracks,
    const SlamSnapshot& slam_snapshot,
    const Track3dDisplayOptions& options
) {
    std::vector<SolidMesh3d> meshes;
    meshes.reserve(slam_snapshot.landmarks.size() + local_tracks.size() + 1);

    // 1. Ego vehicle 3D block/wedge.
    meshes.push_back(build_ego_car_mesh(viewport));

    // 2. Global persistent landmarks transformed from $\mathcal{F}_w$ into $\mathcal{F}_v$.
    if (options.show_global_cones) {
        for (const UiLandmark& lm : slam_snapshot.landmarks) {
            if (!lm.is_active()) {
                continue;
            }
            const utils::Position2d pos_veh =
                slam_snapshot.odometry.current_pose.inverse_transform_point(lm.position);
            const bool observed_now = lm.is_observed_in_frame(slam_snapshot.frame_index);
            const bool is_confirmed = (lm.status == mapping::LandmarkStatus::Confirmed);

            const uint8_t face_alpha = is_confirmed
                ? (observed_now ? 255 : 225)
                : (observed_now ? 165 : 115);
            const ImU32 edge_col = is_confirmed
                ? IM_COL32(245, 250, 255, observed_now ? 225 : 140)
                : cone_color_to_imgui(lm.color, observed_now ? 240 : 170);
            const float edge_w = observed_now ? 1.4f : 1.0f;

            std::string label;
            if (options.show_labels) {
                label = is_confirmed
                    ? std::format("L#{}", lm.id)
                    : std::format("L#{}?", lm.id);
            }

            meshes.push_back(build_cone_mesh(
                viewport,
                pos_veh,
                lm.color,
                face_alpha,
                edge_col,
                edge_w,
                observed_now,
                IM_COL32(120, 245, 255, 230),
                std::move(label),
                is_confirmed
                    ? IM_COL32(235, 242, 252, 240)
                    : IM_COL32(235, 215, 155, 225)
            ));
        }
    }

    // 3. Local cone tracks in $\mathcal{F}_v$.
    if (options.show_local_cones) {
        const bool global_empty =
            !options.show_global_cones || slam_snapshot.landmarks.empty();
        for (const tracking::ConeTrack& track : local_tracks) {
            if (track.missed_frames > TRACK_3D_MAX_COASTING_FRAMES) {
                continue;
            }
            const bool is_confirmed = (track.state == tracking::TrackState::Confirmed);
            const bool is_coasting = (track.missed_frames > 0);

            // When global landmarks are also shown, render local tracks with a translucent fill
            // and bright cyan wireframe/base ring so local vs. global alignment is clearly visible.
            const uint8_t face_alpha = global_empty
                ? (is_coasting ? 115 : (is_confirmed ? 235 : 165))
                : (is_coasting ? 45  : (is_confirmed ? 95  : 65));
            const ImU32 edge_col = is_coasting
                ? IM_COL32(130, 210, 235, 145)
                : IM_COL32(95, 245, 255, 225);

            std::string label;
            if (options.show_labels) {
                label = is_coasting
                    ? std::format("T#{}~", track.id)
                    : (is_confirmed
                        ? std::format("T#{}", track.id)
                        : std::format("T#{}?", track.id));
            }

            meshes.push_back(build_cone_mesh(
                viewport,
                track.position,
                track.color,
                face_alpha,
                edge_col,
                1.3f,
                true,
                IM_COL32(95, 245, 255, is_coasting ? 140 : 230),
                std::move(label),
                IM_COL32(175, 245, 255, 235)
            ));
        }
    }

    // Painter's algorithm: sort all 3D solids from farthest camera depth $Z_c$ to nearest.
    std::ranges::sort(meshes, [](const SolidMesh3d& a, const SolidMesh3d& b) {
        return a.camera_depth_m > b.camera_depth_m;
    });

    for (const SolidMesh3d& mesh : meshes) {
        if (mesh.camera_depth_m >= viewport.near_z_m() &&
            mesh.camera_depth_m <= viewport.far_z_m()) {
            draw_solid_mesh_3d(draw_list, viewport, mesh, options.show_labels);
        }
    }
}

// Draws a compact legend in the top-right corner of the 3D track canvas.
void draw_3d_legend_overlay(
    ImDrawList* draw_list,
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    const std::vector<tracking::ConeTrack>& local_tracks,
    const SlamSnapshot& slam_snapshot
) {
    size_t active_local_count = 0;
    for (const tracking::ConeTrack& t : local_tracks) {
        if (t.missed_frames <= TRACK_3D_MAX_COASTING_FRAMES) {
            ++active_local_count;
        }
    }

    constexpr float box_w = 192.0f;
    constexpr float box_h = 105.0f;
    const float x0 = canvas_max.x - box_w - 10.0f;
    const float y0 = canvas_min.y + 10.0f;

    draw_list->AddRectFilled(
        ImVec2(x0, y0),
        ImVec2(x0 + box_w, y0 + box_h),
        IM_COL32(14, 18, 26, 210),
        4.0f
    );
    draw_list->AddRect(
        ImVec2(x0, y0),
        ImVec2(x0 + box_w, y0 + box_h),
        IM_COL32(60, 72, 88, 175),
        4.0f
    );

    const float marker_x = x0 + 14.0f;
    const float text_x = x0 + 28.0f;

    // Row 1: Ego Vehicle (Rigid Follow Cam)
    const float y1 = y0 + 14.0f;
    draw_list->AddRectFilled(
        ImVec2(marker_x - 5.0f, y1 - 4.0f),
        ImVec2(marker_x + 5.0f, y1 + 4.0f),
        IM_COL32(25, 225, 45, 245),
        1.5f
    );
    draw_list->AddText(
        ImVec2(text_x, y1 - 7.0f),
        IM_COL32(225, 240, 230, 235),
        "Ego Car (Follow Cam)"
    );

    // Row 2: Global Landmarks (Confirmed + Tentative)
    const float y2 = y0 + 33.0f;
    draw_list->AddRectFilled(
        ImVec2(marker_x - 4.5f, y2 - 4.5f),
        ImVec2(marker_x + 4.5f, y2 + 4.5f),
        IM_COL32(255, 225, 20, 245),
        1.0f
    );
    const std::string global_str = std::format(
        "Global Cones ({}C/{}T)",
        slam_snapshot.map_diagnostics.confirmed_landmarks,
        slam_snapshot.map_diagnostics.tentative_landmarks
    );
    draw_list->AddText(
        ImVec2(text_x, y2 - 7.0f),
        IM_COL32(235, 242, 252, 235),
        global_str.c_str()
    );

    // Row 3: Local Cone Tracks
    const float y3 = y0 + 52.0f;
    draw_list->AddRect(
        ImVec2(marker_x - 4.5f, y3 - 4.5f),
        ImVec2(marker_x + 4.5f, y3 + 4.5f),
        IM_COL32(95, 245, 255, 235),
        1.0f,
        0,
        1.5f
    );
    const std::string local_str = std::format("Local Cones ({})", active_local_count);
    draw_list->AddText(
        ImVec2(text_x, y3 - 7.0f),
        IM_COL32(185, 245, 255, 235),
        local_str.c_str()
    );

    // Row 4: 2-Sigma Ground Uncertainty Ellipses
    const float y4 = y0 + 71.0f;
    draw_list->AddCircle(
        ImVec2(marker_x, y4),
        4.8f,
        IM_COL32(65, 165, 255, 220),
        14,
        1.4f
    );
    draw_list->AddText(
        ImVec2(text_x, y4 - 7.0f),
        IM_COL32(195, 210, 230, 225),
        "2-Sigma Ellipses"
    );

    // Row 5: Reconstructed Track Boundaries & Cubic Spline
    const planning::TrackReconstructionResult& recon = slam_snapshot.track_reconstruction;
    const float y5 = y0 + 90.0f;
    const ImU32 sp_col = recon.is_closed_loop
        ? IM_COL32(85, 255, 190, 245)
        : (recon.has_valid_spline()
            ? IM_COL32(145, 235, 255, 235)
            : IM_COL32(135, 145, 165, 185));
    draw_list->AddLine(
        ImVec2(marker_x - 6.0f, y5),
        ImVec2(marker_x + 6.0f, y5),
        sp_col,
        2.2f
    );
    const std::string sp_str = recon.is_closed_loop
        ? std::format("Closed Spline ({:.0f}m)", utils::siValue(recon.spline.total_arc_length))
        : (recon.has_valid_spline()
            ? std::format("Partial Spline ({:.0f}m)", utils::siValue(recon.spline.total_arc_length))
            : std::string("Spline (Waiting)"));
    draw_list->AddText(
        ImVec2(text_x, y5 - 7.0f),
        sp_col,
        sp_str.c_str()
    );
}

} // namespace

void draw_track_3d_panel(
    const char* panel_id,
    const char* title,
    const std::vector<tracking::ConeTrack>& local_tracks,
    const SlamSnapshot& slam_snapshot,
    ImVec2 panel_size
) {
    static Track3dDisplayOptions options{};

    if (ImGui::BeginChild(panel_id, panel_size, ImGuiChildFlags_Borders)) {
        ImGui::TextUnformatted(title);
        ImGui::SameLine(0.0f, 16.0f);
        ImGui::Checkbox("Global", &options.show_global_cones);
        ImGui::SameLine(0.0f, 10.0f);
        ImGui::Checkbox("Local", &options.show_local_cones);
        ImGui::SameLine(0.0f, 10.0f);
        ImGui::Checkbox("Ellipses", &options.show_ellipses);
        ImGui::SameLine(0.0f, 10.0f);
        ImGui::Checkbox("Track", &options.show_track);
        ImGui::SameLine(0.0f, 10.0f);
        ImGui::Checkbox("IDs", &options.show_labels);
        ImGui::Separator();

        const ImVec2 avail = ImGui::GetContentRegionAvail();
        if (avail.x > 10.0f && avail.y > 10.0f) {
            const ImVec2 canvas_min = ImGui::GetCursorScreenPos();
            const ImVec2 canvas_max(
                canvas_min.x + avail.x,
                canvas_min.y + avail.y
            );

            const ChaseViewport viewport(
                canvas_min,
                canvas_max,
                slam_snapshot.odometry.current_pose
            );

            ImDrawList* draw_list = ImGui::GetWindowDrawList();
            draw_list->PushClipRect(canvas_min, canvas_max, true);

            draw_sky_and_ground_background(draw_list, canvas_min, canvas_max, viewport);
            draw_world_ground_grid(
                draw_list,
                viewport,
                slam_snapshot.odometry.current_pose
            );
            draw_all_uncertainty_ellipses(
                draw_list,
                viewport,
                local_tracks,
                slam_snapshot,
                options
            );
            draw_3d_reconstructed_track(
                draw_list,
                viewport,
                slam_snapshot,
                options
            );
            draw_3d_trajectories(draw_list, viewport, slam_snapshot);
            draw_3d_cones_and_car(
                draw_list,
                viewport,
                local_tracks,
                slam_snapshot,
                options
            );
            draw_3d_legend_overlay(
                draw_list,
                canvas_min,
                canvas_max,
                local_tracks,
                slam_snapshot
            );

            draw_list->PopClipRect();
            ImGui::Dummy(avail);
        }
    }
    ImGui::EndChild();
}

} // namespace ui

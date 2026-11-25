#include "ui/perspective_3d.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace ui {

PerspectiveViewport::PerspectiveViewport(
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    float fx_px,
    float fy_px,
    float cx_px,
    float cy_px,
    double near_clip_m,
    double far_clip_m,
    const geometry::Pose2d& world_from_vehicle,
    const geometry::CameraToVehicleTransform& cam_to_veh
) noexcept
    : canvas_min_px(canvas_min),
      canvas_max_px(canvas_max),
      fx_px(std::max(1.0f, fx_px)),
      fy_px(std::max(1.0f, fy_px)),
      cx_px(cx_px),
      cy_px(cy_px),
      near_clip_m(std::max(0.05, near_clip_m)),
      far_clip_m(std::max(this->near_clip_m + 1.0, far_clip_m)),
      world_from_veh(world_from_vehicle),
      cam_to_veh(cam_to_veh) {
    const float height = std::max(1.0f, canvas_max.y - canvas_min.y);

    // Compute the screen Y coordinate of a forward horizontal ground ray $(+X_v, 0, 0)$ at infinity.
    const Eigen::Vector3d forward_ray_cam =
        this->cam_to_veh.vehicle_to_camera_ray(Eigen::Vector3d::UnitX());
    if (forward_ray_cam.z() > 1.0e-3) {
        const float raw_horizon_y =
            this->cy_px +
            this->fy_px * static_cast<float>(forward_ray_cam.y() / forward_ray_cam.z());
        this->horizon_y_px = std::clamp(raw_horizon_y, canvas_min.y, canvas_max.y);
    } else {
        this->horizon_y_px = canvas_min.y + 0.25f * height;
    }
}

PerspectiveViewport PerspectiveViewport::from_chase_camera(
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    const geometry::Pose2d& world_from_vehicle,
    const ChaseCameraConfig& config
) noexcept {
    const float width = std::max(1.0f, canvas_max.x - canvas_min.x);
    const float height = std::max(1.0f, canvas_max.y - canvas_min.y);
    const float cx = canvas_min.x + 0.5f * width;
    const float cy = canvas_min.y + 0.5f * height;

    const double half_hfov_rad = std::clamp(
        0.5 * utils::siValue(config.hfov),
        0.10,
        1.45
    );
    const float focal = width / static_cast<float>(2.0 * std::tan(half_hfov_rad));
    const geometry::CameraToVehicleTransform cam_to_veh(
        config.mount_position,
        config.roll,
        config.pitch,
        config.yaw
    );

    return PerspectiveViewport(
        canvas_min,
        canvas_max,
        focal,
        focal,
        cx,
        cy,
        utils::siValue(config.near_clip_z),
        utils::siValue(config.far_clip_z),
        world_from_vehicle,
        cam_to_veh
    );
}

PerspectiveViewport PerspectiveViewport::from_calibrated_camera(
    ImVec2 image_min,
    ImVec2 image_max,
    int32_t texture_width,
    int32_t texture_height,
    const geometry::Pose2d& world_from_vehicle,
    const mapping::CameraCalibration& calibration,
    utils::Length near_clip_z,
    utils::Length far_clip_z
) noexcept {
    const double tex_w = std::max(1.0, static_cast<double>(texture_width));
    const double tex_h = std::max(1.0, static_cast<double>(texture_height));
    const double img_w = std::max(1.0, static_cast<double>(image_max.x - image_min.x));
    const double img_h = std::max(1.0, static_cast<double>(image_max.y - image_min.y));

    const double scale_x = img_w / tex_w;
    const double scale_y = img_h / tex_h;

    const float fx = static_cast<float>(calibration.fx_px * scale_x);
    const float fy = static_cast<float>(calibration.fy_px * scale_y);
    const float cx = image_min.x + static_cast<float>(calibration.cx_px * scale_x);
    const float cy = image_min.y + static_cast<float>(calibration.cy_px * scale_y);

    return PerspectiveViewport(
        image_min,
        image_max,
        fx,
        fy,
        cx,
        cy,
        utils::siValue(near_clip_z),
        utils::siValue(far_clip_z),
        world_from_vehicle,
        calibration.camera_to_vehicle_transform()
    );
}

utils::Position3d PerspectiveViewport::world_to_vehicle(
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

utils::Position3d PerspectiveViewport::vehicle_to_camera(
    const utils::Position3d& point_veh
) const noexcept {
    return this->cam_to_veh.vehicle_to_camera_point(point_veh);
}

utils::Position3d PerspectiveViewport::world_to_camera(
    const utils::Position2d& world_xy,
    utils::Length z
) const noexcept {
    return this->vehicle_to_camera(this->world_to_vehicle(world_xy, z));
}

std::optional<ImVec2> PerspectiveViewport::project_camera_point(
    const utils::Position3d& point_cam
) const noexcept {
    const Eigen::Vector3d p_c = utils::siValue(point_cam);
    if (!p_c.allFinite() || p_c.z() < this->near_clip_m) {
        return std::nullopt;
    }

    const float u = this->cx_px + this->fx_px * static_cast<float>(p_c.x() / p_c.z());
    const float v = this->cy_px + this->fy_px * static_cast<float>(p_c.y() / p_c.z());
    return ImVec2(u, v);
}

std::optional<ImVec2> PerspectiveViewport::project_vehicle_point(
    const utils::Position3d& point_veh
) const noexcept {
    return this->project_camera_point(this->vehicle_to_camera(point_veh));
}

std::optional<ImVec2> PerspectiveViewport::project_world_point(
    const utils::Position2d& world_xy,
    utils::Length z
) const noexcept {
    return this->project_camera_point(this->world_to_camera(world_xy, z));
}

std::optional<std::pair<ImVec2, ImVec2>> PerspectiveViewport::clip_and_project_camera_segment(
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

std::optional<std::pair<ImVec2, ImVec2>> PerspectiveViewport::clip_and_project_vehicle_segment(
    const utils::Position3d& a_veh,
    const utils::Position3d& b_veh
) const noexcept {
    return this->clip_and_project_camera_segment(
        this->vehicle_to_camera(a_veh),
        this->vehicle_to_camera(b_veh)
    );
}

bool PerspectiveViewport::is_near_canvas(ImVec2 pt, float margin_px) const noexcept {
    return pt.x >= (this->canvas_min_px.x - margin_px) &&
           pt.x <= (this->canvas_max_px.x + margin_px) &&
           pt.y >= (this->canvas_min_px.y - margin_px) &&
           pt.y <= (this->canvas_max_px.y + margin_px);
}

ImU32 scale_rgb(
    perception::RgbColor rgb,
    double brightness,
    uint8_t alpha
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

void draw_clipped_camera_polygon(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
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

void draw_world_ground_segment(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
    const utils::Position2d& w0,
    const utils::Position2d& w1,
    utils::Length z_offset,
    const GroundSegmentStyle& style
) {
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
        1.0 - style.far_fade_strength * (mean_z / viewport.far_z_m()),
        style.min_fade,
        1.0
    );

    if (style.draw_dark_outline) {
        const auto outline_a = static_cast<uint8_t>(
            std::lround(static_cast<double>(style.outline_alpha) * fade)
        );
        draw_list->AddLine(
            seg->first,
            seg->second,
            IM_COL32(8, 12, 18, outline_a),
            style.width_px + style.outline_extra_px
        );
    }

    const auto alpha = static_cast<uint8_t>(
        std::lround(static_cast<double>(style.base_alpha) * fade)
    );
    draw_list->AddLine(
        seg->first,
        seg->second,
        IM_COL32(style.rgb.r, style.rgb.g, style.rgb.b, alpha),
        style.width_px
    );
}

void draw_track_boundaries_3d(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
    const planning::TrackReconstructionResult& recon,
    utils::Length z_offset,
    float width_px,
    bool draw_dark_outline,
    bool use_spline_boundaries,
    bool show_raw_cone_chords
) {
    constexpr utils::Length max_rail_segment_length = utils::length(11.0);
    const bool render_splines = use_spline_boundaries && recon.has_valid_boundary_corridor();

    auto draw_raw_rail = [&](const std::vector<planning::BoundaryCone>& boundary,
                             perception::RgbColor rgb,
                             uint8_t alpha,
                             float stroke_w,
                             bool outline) {
        if (boundary.size() < 2) {
            return;
        }
        const GroundSegmentStyle style{
            .rgb = rgb,
            .base_alpha = alpha,
            .width_px = stroke_w,
            .draw_dark_outline = outline
        };

        for (size_t i = 1; i < boundary.size(); ++i) {
            if (utils::distance(boundary[i - 1].position, boundary[i].position) >
                max_rail_segment_length) {
                continue;
            }
            draw_world_ground_segment(
                draw_list,
                viewport,
                boundary[i - 1].position,
                boundary[i].position,
                z_offset,
                style
            );
        }
        if (recon.is_closed_loop &&
            boundary.size() >= 3 &&
            utils::distance(boundary.back().position, boundary.front().position) <=
                max_rail_segment_length) {
            draw_world_ground_segment(
                draw_list,
                viewport,
                boundary.back().position,
                boundary.front().position,
                z_offset,
                style
            );
        }
    };

    const perception::RgbColor blue_rgb = perception::cone_color_to_rgb(perception::ConeColor::Blue);
    const perception::RgbColor yellow_rgb = perception::cone_color_to_rgb(perception::ConeColor::Yellow);

    // Optional faint raw cone-to-cone chords underneath the smooth spline rails for visual A/B evaluation.
    if (!render_splines || show_raw_cone_chords) {
        const uint8_t chord_alpha = render_splines ? 90 : 225;
        const float chord_w = render_splines ? std::max(1.0f, width_px * 0.55f) : width_px;
        const bool chord_outline = !render_splines && draw_dark_outline;
        draw_raw_rail(recon.left_boundary, blue_rgb, chord_alpha, chord_w, chord_outline);
        draw_raw_rail(recon.right_boundary, yellow_rgb, chord_alpha, chord_w, chord_outline);
    }

    if (!render_splines) {
        return;
    }

    const std::vector<planning::CorridorSamplePoint>& samples = recon.boundary_corridor.samples;
    if (samples.size() < 2) {
        return;
    }

    const GroundSegmentStyle left_solid{
        .rgb = blue_rgb,
        .base_alpha = 230,
        .width_px = width_px,
        .draw_dark_outline = draw_dark_outline
    };
    const GroundSegmentStyle left_bridged{
        .rgb = blue_rgb,
        .base_alpha = 145,
        .width_px = std::max(1.4f, width_px * 0.80f),
        .draw_dark_outline = draw_dark_outline,
        .outline_alpha = 90
    };
    const GroundSegmentStyle right_solid{
        .rgb = yellow_rgb,
        .base_alpha = 230,
        .width_px = width_px,
        .draw_dark_outline = draw_dark_outline
    };
    const GroundSegmentStyle right_bridged{
        .rgb = yellow_rgb,
        .base_alpha = 145,
        .width_px = std::max(1.4f, width_px * 0.80f),
        .draw_dark_outline = draw_dark_outline,
        .outline_alpha = 90
    };

    for (size_t i = 1; i < samples.size(); ++i) {
        const planning::CorridorSamplePoint& prev = samples[i - 1];
        const planning::CorridorSamplePoint& curr = samples[i];
        const bool dash_on = ((i / 2) % 2) == 0;

        const bool l_bridged = prev.left_gap_bridged || curr.left_gap_bridged;
        if (!l_bridged || dash_on) {
            draw_world_ground_segment(
                draw_list,
                viewport,
                prev.left_position,
                curr.left_position,
                z_offset,
                l_bridged ? left_bridged : left_solid
            );
        }

        const bool r_bridged = prev.right_gap_bridged || curr.right_gap_bridged;
        if (!r_bridged || dash_on) {
            draw_world_ground_segment(
                draw_list,
                viewport,
                prev.right_position,
                curr.right_position,
                z_offset,
                r_bridged ? right_bridged : right_solid
            );
        }
    }
}

void draw_track_spline_3d(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
    const planning::TrackReconstructionResult& recon,
    utils::Length z_offset,
    bool draw_dark_outline
) {
    if (!recon.has_valid_spline()) {
        return;
    }

    const std::vector<planning::SplineSamplePoint>& samples = recon.spline.samples;
    if (samples.size() < 2) {
        return;
    }

    const perception::RgbColor spline_rgb = recon.is_closed_loop
        ? perception::RgbColor{80, 255, 190}
        : perception::RgbColor{140, 235, 255};
    const float spline_w = recon.is_closed_loop ? 2.8f : 2.3f;

    const GroundSegmentStyle spline_style{
        .rgb = spline_rgb,
        .base_alpha = 240,
        .width_px = spline_w,
        .draw_dark_outline = draw_dark_outline
    };
    for (size_t i = 1; i < samples.size(); ++i) {
        draw_world_ground_segment(
            draw_list,
            viewport,
            samples[i - 1].position,
            samples[i].position,
            z_offset,
            spline_style
        );
    }

    // Draw subtle directional heading chevrons spaced along the spline arc length.
    const GroundSegmentStyle chevron_style{
        .rgb = spline_rgb,
        .base_alpha = 185,
        .width_px = 1.4f,
        .draw_dark_outline = draw_dark_outline,
        .outline_extra_px = 1.2f,
        .outline_alpha = 110
    };
    const utils::Length chevron_z = z_offset + utils::length(0.002);

    double next_chevron_s_m = 3.0;
    constexpr double chevron_step_m = 6.0;
    constexpr double chevron_tip_fwd_m = 0.20;
    constexpr double chevron_wing_back_m = 0.14;
    constexpr double chevron_wing_half_w_m = 0.14;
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
        const utils::Position2d tip = utils::pos2d(center_m + chevron_tip_fwd_m * fwd);
        const utils::Position2d wing_l = utils::pos2d(
            center_m - chevron_wing_back_m * fwd + chevron_wing_half_w_m * left
        );
        const utils::Position2d wing_r = utils::pos2d(
            center_m - chevron_wing_back_m * fwd - chevron_wing_half_w_m * left
        );

        draw_world_ground_segment(draw_list, viewport, wing_l, tip, chevron_z, chevron_style);
        draw_world_ground_segment(draw_list, viewport, wing_r, tip, chevron_z, chevron_style);
    }
}

} // namespace ui

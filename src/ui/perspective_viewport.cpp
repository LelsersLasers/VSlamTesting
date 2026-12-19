#include "ui/perspective_viewport.hpp"

#include <algorithm>
#include <array>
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
    const camera::CameraCalibration& calibration,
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

    if ((p0.z() < this->near_clip_m && p1.z() < this->near_clip_m) ||
        (p0.z() > this->far_clip_m && p1.z() > this->far_clip_m)) {
        return std::nullopt;
    }

    if (p0.z() < this->near_clip_m) {
        const double t = (this->near_clip_m - p0.z()) / (p1.z() - p0.z());
        p0 = p0 + t * (p1 - p0);
        p0.z() = this->near_clip_m;
    } else if (p1.z() < this->near_clip_m) {
        const double t = (this->near_clip_m - p1.z()) / (p0.z() - p1.z());
        p1 = p1 + t * (p0 - p1);
        p1.z() = this->near_clip_m;
    }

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
    utils::RgbColor rgb,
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

namespace {

void emit_screen_polygon(
    ImDrawList* draw_list,
    std::span<const ImVec2> screen_pts,
    ImU32 fill_col,
    ImU32 stroke_col,
    float stroke_width
) {
    ImVec2 centroid(0.0f, 0.0f);
    for (const ImVec2& pt : screen_pts) {
        centroid.x += pt.x;
        centroid.y += pt.y;
    }
    const float inv_n = 1.0f / static_cast<float>(screen_pts.size());
    centroid.x *= inv_n;
    centroid.y *= inv_n;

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

} // namespace

void draw_clipped_camera_polygon(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
    std::span<const Eigen::Vector3d> poly_cam,
    ImU32 fill_col,
    ImU32 stroke_col,
    float stroke_width
) {
    if (poly_cam.size() < 3) {
        return;
    }

    const double z_near = viewport.near_z_m();
    const double z_far = viewport.far_z_m();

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

    // Fast zero-allocation stack path for typical polygons (covariance ellipses are 32 vertices).
    constexpr size_t kStackCap = 64;
    if (poly_cam.size() * 2 <= kStackCap) {
        std::array<Eigen::Vector3d, kStackCap> clipped{};
        size_t clipped_count = 0;
        for (size_t i = 0; i < poly_cam.size(); ++i) {
            const Eigen::Vector3d& curr = poly_cam[i];
            const Eigen::Vector3d& prev = poly_cam[(i + poly_cam.size() - 1) % poly_cam.size()];
            const bool curr_in = (curr.z() >= z_near);
            const bool prev_in = (prev.z() >= z_near);

            if (curr_in != prev_in) {
                const double t = (z_near - prev.z()) / (curr.z() - prev.z());
                Eigen::Vector3d inter = prev + t * (curr - prev);
                inter.z() = z_near;
                clipped[clipped_count++] = inter;
            }
            if (curr_in) {
                clipped[clipped_count++] = curr;
            }
        }
        if (clipped_count < 3) {
            return;
        }

        std::array<ImVec2, kStackCap> screen_pts{};
        for (size_t i = 0; i < clipped_count; ++i) {
            const auto proj = viewport.project_camera_point(utils::pos3d(clipped[i]));
            if (!proj.has_value()) {
                return;
            }
            screen_pts[i] = *proj;
        }
        emit_screen_polygon(
            draw_list,
            std::span<const ImVec2>(screen_pts.data(), clipped_count),
            fill_col,
            stroke_col,
            stroke_width
        );
        return;
    }

    // Heap fallback for unusually large polygons.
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
    for (const Eigen::Vector3d& pt_c : clipped) {
        const auto proj = viewport.project_camera_point(utils::pos3d(pt_c));
        if (!proj.has_value()) {
            return;
        }
        screen_pts.push_back(*proj);
    }
    emit_screen_polygon(draw_list, screen_pts, fill_col, stroke_col, stroke_width);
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

} // namespace ui

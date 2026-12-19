#include "config/ui_config_io.hpp"

#include <cstdint>
#include <stdexcept>

namespace config::detail {

void load_ui_config(MapReader& top, SystemConfig& cfg) {
    top.read_tiered_section(
        "ui",
        [&](MapReader& k) {
            auto& u = cfg.ui;
            k.read_scalar_gt("window_width_px", u.window_width_px, 0);
            k.read_scalar_gt("window_height_px", u.window_height_px, 0);
            k.read_scalar_ge("max_coasting_frames", u.max_coasting_frames, uint32_t{0});
            k.read_scalar_gt("ellipse_sigma", u.ellipse_sigma, 0.0);
            k.read_speed_gt_mps("max_color_speed_mps", u.max_color_speed);
            k.read_length_gt_m("max_rail_segment_length_m", u.max_rail_segment_length);
        },
        [&](MapReader& in) {
            auto& u = cfg.ui;
            in.read_section("local_map", [&](MapReader& lm) {
                lm.read_length_m("min_x_m", u.local_map.min_x);
                lm.read_length_m("max_x_m", u.local_map.max_x);
                if (u.local_map.min_x >= u.local_map.max_x) {
                    throw std::runtime_error("ui.internal.local_map.min_x_m must be < max_x_m.");
                }
                lm.read_length_gt_m("half_y_m", u.local_map.half_y);
                lm.read_length_gt_m("grid_step_m", u.local_map.grid_step);
            });

            in.read_section("global_map", [&](MapReader& gm) {
                gm.read_length_gt_m("min_span_m", u.global_map.min_span);
                gm.read_length_ge_m("margin_m", u.global_map.margin);
                gm.read_scalar_ge(
                    "closure_overlay_display_frames",
                    u.global_map.closure_overlay_display_frames,
                    uint64_t{0}
                );
                gm.read_scalar_ge(
                    "recent_rejection_display_frames",
                    u.global_map.recent_rejection_display_frames,
                    uint64_t{0}
                );
                gm.read_length_ge_m("min_visible_shift_m", u.global_map.min_visible_shift);
            });

            in.read_section("track_3d", [&](MapReader& t3) {
                t3.read_section("chase_camera", [&](MapReader& cc) {
                    double mx = utils::siValue(utils::x(u.track_3d.chase_camera.mount_position));
                    double my = utils::siValue(utils::y(u.track_3d.chase_camera.mount_position));
                    double mz = utils::siValue(utils::z(u.track_3d.chase_camera.mount_position));
                    cc.read_scalar("mount_x_m", mx);
                    cc.read_scalar("mount_y_m", my);
                    cc.read_scalar_gt("mount_z_m", mz, 0.0);
                    u.track_3d.chase_camera.mount_position = utils::pos3d(mx, my, mz);
                    cc.read_deg_angle("roll_deg", u.track_3d.chase_camera.roll);
                    cc.read_deg_angle("pitch_deg", u.track_3d.chase_camera.pitch);
                    cc.read_deg_angle("yaw_deg", u.track_3d.chase_camera.yaw);
                    cc.read_deg_angle_range("hfov_deg", u.track_3d.chase_camera.hfov, 1.0, 179.0);
                    cc.read_length_gt_m("near_clip_z_m", u.track_3d.chase_camera.near_clip_z);
                    cc.read_length_gt_m("far_clip_z_m", u.track_3d.chase_camera.far_clip_z);
                    if (u.track_3d.chase_camera.near_clip_z >= u.track_3d.chase_camera.far_clip_z) {
                        throw std::runtime_error(
                            "ui.internal.track_3d.chase_camera.near_clip_z_m must be < far_clip_z_m."
                        );
                    }
                });
                t3.read_length_gt_m("grid_step_m", u.track_3d.grid_step);
                t3.read_length_gt_m("grid_half_span_m", u.track_3d.grid_half_span);
                t3.read_scalar_gt("cone_visual_scale", u.track_3d.cone_visual_scale, 0.0);
                t3.read_length_gt_m("label_max_depth_m", u.track_3d.label_max_depth);
            });

            in.read_section("camera_overlay", [&](MapReader& co) {
                co.read_length_gt_m("near_clip_z_m", u.camera_overlay.near_clip_z);
                co.read_length_gt_m("far_clip_z_m", u.camera_overlay.far_clip_z);
                if (u.camera_overlay.near_clip_z >= u.camera_overlay.far_clip_z) {
                    throw std::runtime_error(
                        "ui.internal.camera_overlay.near_clip_z_m must be < far_clip_z_m."
                    );
                }
                co.read_scalar_range("cone_top_radius_ratio", u.camera_overlay.cone_top_radius_ratio, 0.0, 1.0);
                co.read_scalar_ge("screen_cull_margin_px", u.camera_overlay.screen_cull_margin_px, 0.0f);
                co.read_length_m("track_boundary_z_offset_m", u.camera_overlay.track_boundary_z_offset);
                co.read_length_m("track_spline_z_offset_m", u.camera_overlay.track_spline_z_offset);
            });
        }
    );
}

} // namespace config::detail

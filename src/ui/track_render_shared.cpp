#include "ui/track_render_shared.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Core>

#include "utils/cone_types.hpp"

namespace ui {

void draw_track_boundaries_3d(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
    const UiTrackRenderData& track,
    utils::Length z_offset,
    float width_px,
    bool draw_dark_outline,
    bool use_spline_boundaries,
    bool show_raw_cone_chords,
    utils::Length max_rail_segment_length
) {
    const bool render_splines = use_spline_boundaries && track.has_valid_boundary_corridor();

    auto draw_raw_rail = [&](const std::vector<utils::Position2d>& boundary,
                             utils::RgbColor rgb,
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
            if (utils::distance(boundary[i - 1], boundary[i]) > max_rail_segment_length) {
                continue;
            }
            draw_world_ground_segment(
                draw_list,
                viewport,
                boundary[i - 1],
                boundary[i],
                z_offset,
                style
            );
        }
        if (track.is_closed_loop &&
            boundary.size() >= 3 &&
            utils::distance(boundary.back(), boundary.front()) <= max_rail_segment_length) {
            draw_world_ground_segment(
                draw_list,
                viewport,
                boundary.back(),
                boundary.front(),
                z_offset,
                style
            );
        }
    };

    const utils::RgbColor blue_rgb = utils::cone_color_to_rgb(utils::ConeColor::Blue);
    const utils::RgbColor yellow_rgb = utils::cone_color_to_rgb(utils::ConeColor::Yellow);

    if (!render_splines || show_raw_cone_chords) {
        const uint8_t chord_alpha = render_splines ? 90 : 225;
        const float chord_w = render_splines ? std::max(1.0f, width_px * 0.55f) : width_px;
        const bool chord_outline = !render_splines && draw_dark_outline;
        draw_raw_rail(track.left_boundary, blue_rgb, chord_alpha, chord_w, chord_outline);
        draw_raw_rail(track.right_boundary, yellow_rgb, chord_alpha, chord_w, chord_outline);
    }

    if (!render_splines) {
        return;
    }

    const std::vector<UiTrackCorridorSample>& samples = track.corridor_samples;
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
        const UiTrackCorridorSample& prev = samples[i - 1];
        const UiTrackCorridorSample& curr = samples[i];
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
    const UiTrackRenderData& track,
    utils::Length z_offset,
    bool draw_dark_outline
) {
    if (!track.has_valid_spline()) {
        return;
    }

    const std::vector<UiTrackSplineSample>& samples = track.spline_samples;
    const utils::RgbColor spline_rgb = track.is_closed_loop
        ? utils::RgbColor{80, 255, 190}
        : utils::RgbColor{140, 235, 255};
    const float spline_w = track.is_closed_loop ? 2.8f : 2.3f;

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
    for (const UiTrackSplineSample& sp : samples) {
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

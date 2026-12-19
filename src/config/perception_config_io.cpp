#include "config/perception_config_io.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace config::detail {

namespace {

void read_hsv_range(MapReader& r, perception::HsvRange& band) {
    r.read_scalar_range("h_min", band.h_min, 0, 179);
    r.read_scalar_range("s_min", band.s_min, 0, 255);
    r.read_scalar_range("v_min", band.v_min, 0, 255);
    r.read_scalar_range("h_max", band.h_max, 0, 179);
    r.read_scalar_range("s_max", band.s_max, 0, 255);
    r.read_scalar_range("v_max", band.v_max, 0, 255);
    if (band.h_min > band.h_max || band.s_min > band.s_max || band.v_min > band.v_max) {
        throw std::runtime_error("HSV range min values must be <= max values.");
    }
}

} // namespace

void load_perception_config(MapReader& top, SystemConfig& cfg) {
    top.read_section("perception", [&](MapReader& r) {
        r.read_tiered_section(
            "yolo",
            [&](MapReader& k) {
                auto& yc = cfg.yolo_detector;
                k.read_scalar("model_path", yc.model_path);
                k.read_scalar_gt("input_size_px", yc.input_size, 0);
                k.read_scalar_gt("num_threads", yc.num_threads, 0);
                k.read_scalar_range("confidence_threshold", yc.confidence_threshold, 0.0f, 1.0f);
                k.read_scalar_range("nms_iou_threshold", yc.nms_iou_threshold, 0.0f, 1.0f);
            },
            [&](MapReader& in) {
                auto& yc = cfg.yolo_detector;
                int32_t gray = yc.letterbox_fill_gray;
                in.read_scalar_range("letterbox_fill_gray", gray, 0, 255);
                yc.letterbox_fill_gray = static_cast<uint8_t>(gray);
                in.read_scalar("input_tensor_name", yc.input_tensor_name);
                in.read_scalar("output_tensor_name", yc.output_tensor_name);
                in.read_scalar_ge("blue_class_id", yc.blue_class_id, 0);
                in.read_scalar_ge("big_orange_class_id", yc.big_orange_class_id, 0);
                in.read_scalar_ge("orange_class_id", yc.orange_class_id, 0);
                in.read_scalar_ge("yellow_class_id", yc.yellow_class_id, 0);
            }
        );

        r.read_tiered_section(
            "classic",
            [&](MapReader& k) {
                auto& cc = cfg.classic_detector;
                k.read_scalar_ge("min_blob_area_px2", cc.min_blob_area, 0.0);
                k.read_scalar_ge("min_cone_area_px2", cc.min_cone_area, 0.0);
                k.read_scalar_gt("min_width_px", cc.min_width, 0);
                k.read_scalar_gt("min_height_px", cc.min_height, 0);
                k.read_scalar_gt("min_aspect_ratio", cc.min_aspect_ratio, 0.0);
                k.read_scalar_gt("max_aspect_ratio", cc.max_aspect_ratio, 0.0);
                k.read_scalar_range("min_fill_ratio", cc.min_fill_ratio, 0.0, 1.0);
                k.read_scalar_range("max_fill_ratio", cc.max_fill_ratio, 0.0, 1.0);
                if (cc.min_aspect_ratio > cc.max_aspect_ratio ||
                    cc.min_fill_ratio > cc.max_fill_ratio) {
                    throw std::runtime_error(
                        "perception.classic aspect/fill ratio min must be <= max."
                    );
                }
                k.read_section("hsv_blue", [&](MapReader& b) { read_hsv_range(b, cc.hsv_blue); });
                k.read_section("hsv_yellow", [&](MapReader& b) { read_hsv_range(b, cc.hsv_yellow); });
                k.read_section("hsv_orange_low", [&](MapReader& b) { read_hsv_range(b, cc.hsv_orange_low); });
                k.read_section("hsv_orange_high", [&](MapReader& b) { read_hsv_range(b, cc.hsv_orange_high); });
            },
            [&](MapReader& in) {
                auto& cc = cfg.classic_detector;
                in.read_scalar("min_stripe_vertical_overlap_px", cc.min_stripe_vertical_overlap_px);
                in.read_scalar_ge("min_stripe_gap_allowance_px", cc.min_stripe_gap_allowance_px, 0);
                in.read_scalar_ge("stripe_gap_height_scale", cc.stripe_gap_height_scale, 0.0);
                in.read_scalar_ge("stripe_center_dx_margin_px", cc.stripe_center_dx_margin_px, 0.0);
                in.read_scalar_ge("stripe_min_width_tolerance_px", cc.stripe_min_width_tolerance_px, 0.0);
                in.read_scalar_gt("reference_frame_height_px", cc.reference_frame_height_px, 0.0);
                in.read_scalar_ge("min_expected_height_base_px", cc.min_expected_height_base_px, 0.0);
                in.read_scalar_ge("min_expected_height_slope_px", cc.min_expected_height_slope_px, 0.0);
                in.read_scalar_gt("max_expected_height_base_px", cc.max_expected_height_base_px, 0.0);
                in.read_scalar_ge("max_expected_height_slope_px", cc.max_expected_height_slope_px, 0.0);
                in.read_scalar_gt("big_orange_height_base_px", cc.big_orange_height_base_px, 0.0);
                in.read_scalar_ge("big_orange_height_slope_px", cc.big_orange_height_slope_px, 0.0);
                in.read_scalar_gt("confidence_fill_scale", cc.confidence_fill_scale, 0.0);
                in.read_scalar_range("max_confidence", cc.max_confidence, 0.0f, 1.0f);
                in.read_scalar_gt("morph_open_kernel_size_px", cc.morph_open_kernel_size_px, 0);
                in.read_scalar_gt("morph_close_kernel_width_px", cc.morph_close_kernel_width_px, 0);
                in.read_scalar_gt("morph_close_kernel_height_px", cc.morph_close_kernel_height_px, 0);
            }
        );
    });
}

void load_local_mapping_config(MapReader& top, SystemConfig& cfg) {
    top.read_tiered_section(
        "local_mapping",
        [&](MapReader& k) {
            auto& lm = cfg.local_mapper;
            k.read_length_gt_m("max_range_m", lm.max_range);
            k.read_deg_angle_ge("dynamic_pitch_sigma_deg", lm.dynamic_pitch_sigma);
            k.read_deg_angle_ge("dynamic_roll_sigma_deg", lm.dynamic_roll_sigma);
            k.read_scalar_ge("min_pixel_sigma_u_px", lm.min_pixel_sigma_u_px, 0.0);
            k.read_scalar_ge("min_pixel_sigma_v_px", lm.min_pixel_sigma_v_px, 0.0);
        },
        [&](MapReader& in) {
            auto& lm = cfg.local_mapper;
            in.read_scalar_ge("bbox_fraction_sigma", lm.bbox_fraction_sigma, 0.0);
            in.read_scalar_gt("min_confidence_for_scaling", lm.min_confidence_for_scaling, 0.0);
            in.read_area_ge_m2("covariance_regularization_m2", lm.covariance_regularization);
            in.read_scalar("horizon_ray_z_cutoff", lm.horizon_ray_z_cutoff);
        }
    );
}

} // namespace config::detail

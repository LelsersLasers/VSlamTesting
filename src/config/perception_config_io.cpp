#include "config/perception_config_io.hpp"

#include <cstdint>

namespace config::detail {

void load_perception_config(MapReader& top, SystemConfig& cfg) {
    top.read_tiered_section(
        "perception",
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

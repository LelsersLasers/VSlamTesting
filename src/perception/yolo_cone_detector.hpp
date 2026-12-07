#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

#include "perception/cone_detector.hpp"

namespace perception {

// Configuration parameters for the ONNX Runtime YOLO cone detector.
struct YoloConeDetectorConfig {
    std::string model_path{"models/yolov9t_fsoco.onnx"};
    int32_t input_size{640};
    int32_t num_threads{4};
    float confidence_threshold{0.35f};
    float nms_iou_threshold{0.45f};
    uint8_t letterbox_fill_gray{114};
    std::string input_tensor_name{"images"};
    std::string output_tensor_name{"output0"};
    int32_t blue_class_id{0};
    int32_t big_orange_class_id{1};
    int32_t orange_class_id{2};
    int32_t yellow_class_id{4};
};

// Deep-learning cone detector running an Ultralytics YOLO ONNX model via ONNX Runtime.
class YoloConeDetector final : public IConeDetector {
public:
    // Loads the ONNX model into an Ort::Session and pre-allocates input buffers.
    explicit YoloConeDetector(const YoloConeDetectorConfig& config = {});

    // Runs YOLO inference + Non-Maximum Suppression on a BGR frame.
    [[nodiscard]] std::vector<ConeDetection> detect(const cv::Mat& frame_bgr) override;

    // Returns the display name of the YOLO ONNX detector.
    [[nodiscard]] const char* name() const noexcept override;

private:
    struct LetterboxTransform {
        float scale{1.0f};
        int32_t pad_x{0};
        int32_t pad_y{0};
    };

    // Resizes frame_bgr into a padded square letterbox, fills the NCHW float tensor, and returns the letterbox transform.
    [[nodiscard]] LetterboxTransform preprocess_letterbox(const cv::Mat& frame_bgr);

    YoloConeDetectorConfig config;
    Ort::Env env;
    Ort::SessionOptions session_options;
    Ort::Session session;
    Ort::MemoryInfo memory_info;

    cv::Mat letterboxed_bgr;
    std::vector<float> input_tensor_values;
};

} // namespace perception

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

#include "perception/cone_detector.hpp"

namespace perception {

struct YoloConeDetectorConfig {
    std::string model_path{"models/yolov9t_fsoco.onnx"};
    int32_t input_size{640};
    int32_t num_threads{4};
    float confidence_threshold{0.35f};
    float nms_iou_threshold{0.45f};
};

class YoloConeDetector final : public IConeDetector {
public:
    explicit YoloConeDetector(const YoloConeDetectorConfig& config = {});

    [[nodiscard]] std::vector<ConeDetection> detect(const cv::Mat& frame_bgr) override;
    [[nodiscard]] const char* name() const noexcept override;

private:
    void preprocess_letterbox(
        const cv::Mat& frame_bgr,
        float& out_scale,
        int32_t& out_pad_x,
        int32_t& out_pad_y
    );

    YoloConeDetectorConfig config;
    Ort::Env env;
    Ort::SessionOptions session_options;
    Ort::Session session;
    Ort::MemoryInfo memory_info;

    cv::Mat letterboxed_bgr;
    std::vector<float> input_tensor_values;
};

} // namespace perception

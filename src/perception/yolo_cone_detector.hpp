#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "camera/camera_calibration.hpp"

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
// ONNX Runtime types are hidden behind Pimpl so callers have zero transitive dependency on onnxruntime headers.
class YoloConeDetector {
public:
    explicit YoloConeDetector(const YoloConeDetectorConfig& config = {});
    ~YoloConeDetector();

    YoloConeDetector(const YoloConeDetector&) = delete;
    YoloConeDetector& operator=(const YoloConeDetector&) = delete;
    YoloConeDetector(YoloConeDetector&&) noexcept;
    YoloConeDetector& operator=(YoloConeDetector&&) noexcept;

    // Runs cone detection on a BGR frame and returns detected 2D bounding boxes and sub-pixel base points.
    [[nodiscard]] std::vector<camera::ConeDetection2d> detect(const cv::Mat& frame_bgr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace perception

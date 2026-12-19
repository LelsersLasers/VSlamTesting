#include "perception/yolo_cone_detector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>

namespace perception {

// Maps ONNX model class indices to ConeColor enum values using configured class IDs.
static utils::ConeColor map_model_class_id(
    int32_t class_id,
    const YoloConeDetectorConfig& config
) noexcept {
    if (class_id == config.blue_class_id) {
        return utils::ConeColor::Blue;
    }
    if (class_id == config.big_orange_class_id) {
        return utils::ConeColor::BigOrange;
    }
    if (class_id == config.orange_class_id) {
        return utils::ConeColor::Orange;
    }
    if (class_id == config.yellow_class_id) {
        return utils::ConeColor::Yellow;
    }
    return utils::ConeColor::Unknown;
}

// Computes the Intersection-over-Union ratio:
// $$ \text{IoU}(A, B) = \frac{|A \cap B|}{|A| + |B| - |A \cap B|} $$
static float compute_iou(const camera::ImageRect& a, const camera::ImageRect& b) noexcept {
    const int32_t x1 = std::max(a.x, b.x);
    const int32_t y1 = std::max(a.y, b.y);
    const int32_t x2 = std::min(a.x + a.width, b.x + b.width);
    const int32_t y2 = std::min(a.y + a.height, b.y + b.height);
    const int32_t inter_w = x2 - x1;
    const int32_t inter_h = y2 - y1;
    if (inter_w <= 0 || inter_h <= 0) {
        return 0.0f;
    }

    const int64_t inter_area = static_cast<int64_t>(inter_w) * static_cast<int64_t>(inter_h);
    const int64_t area_a = static_cast<int64_t>(a.width) * static_cast<int64_t>(a.height);
    const int64_t area_b = static_cast<int64_t>(b.width) * static_cast<int64_t>(b.height);
    const int64_t union_area = area_a + area_b - inter_area;
    if (union_area <= 0) {
        return 0.0f;
    }

    return static_cast<float>(inter_area) / static_cast<float>(union_area);
}

// Performs greedy Non-Maximum Suppression (NMS) sorted by descending confidence
// and returns the surviving detections.
[[nodiscard]] static std::vector<camera::ConeDetection2d> suppress_non_maxima(
    const std::vector<camera::ConeDetection2d>& candidates,
    float iou_threshold
) {
    // Sort candidate indices from highest to lowest confidence score.
    std::vector<size_t> order(candidates.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::ranges::sort(order, [&candidates](size_t lhs, size_t rhs) {
        return candidates[lhs].confidence > candidates[rhs].confidence;
    });

    std::vector<camera::ConeDetection2d> kept;
    kept.reserve(candidates.size());
    std::vector<uint8_t> suppressed(candidates.size(), 0);

    // Greedily keep the highest-scoring box and suppress overlapping lower-scoring boxes.
    for (size_t i = 0; i < order.size(); ++i) {
        const size_t idx = order[i];
        if (suppressed[idx] != 0) {
            continue;
        }
        kept.push_back(candidates[idx]);

        for (size_t j = i + 1; j < order.size(); ++j) {
            const size_t next_idx = order[j];
            if (suppressed[next_idx] != 0) {
                continue;
            }
            const float iou = compute_iou(
                candidates[idx].bbox,
                candidates[next_idx].bbox
            );
            if (iou > iou_threshold) {
                suppressed[next_idx] = 1;
            }
        }
    }

    return kept;
}

// Decodes raw YOLO anchor predictions [1, 4 + num_classes, num_anchors] into frame-space candidates.
[[nodiscard]] static std::vector<camera::ConeDetection2d> decode_yolo_candidates(
    const float* out_data,
    size_t num_classes,
    size_t num_anchors,
    float scale,
    int32_t pad_x,
    int32_t pad_y,
    cv::Size frame_size,
    const YoloConeDetectorConfig& config
) {
    std::vector<camera::ConeDetection2d> candidates;
    candidates.reserve(64);

    for (size_t i = 0; i < num_anchors; ++i) {
        int32_t best_class = 0;
        float best_score = out_data[4 * num_anchors + i];
        for (size_t c = 1; c < num_classes; ++c) {
            const float score = out_data[(4 + c) * num_anchors + i];
            if (score > best_score) {
                best_score = score;
                best_class = static_cast<int32_t>(c);
            }
        }

        if (best_score < config.confidence_threshold) {
            continue;
        }

        // Unpad and unscale box center/size back to original frame coordinates:
        // $$ c_x = \frac{\hat{c}_x - p_x}{s}, \quad c_y = \frac{\hat{c}_y - p_y}{s}, \quad w = \frac{\hat{w}}{s}, \quad h = \frac{\hat{h}}{s} $$
        const float cx =
            (out_data[0 * num_anchors + i] - static_cast<float>(pad_x)) / scale;
        const float cy =
            (out_data[1 * num_anchors + i] - static_cast<float>(pad_y)) / scale;
        const float w = out_data[2 * num_anchors + i] / scale;
        const float h = out_data[3 * num_anchors + i] / scale;
        if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) ||
            !std::isfinite(h) || w <= 0.0f || h <= 0.0f) {
            continue;
        }

        // Preserve unclamped sub-pixel bottom-center coordinates for ground projection:
        // $$ \mathbf{p}_b = \left(c_x,\; c_y + \frac{h}{2}\right) $$
        const camera::PixelPoint base_uv{.x = cx, .y = cy + 0.5f * h};

        const int32_t x = static_cast<int32_t>(std::lround(cx - 0.5f * w));
        const int32_t y = static_cast<int32_t>(std::lround(cy - 0.5f * h));
        const int32_t width = std::max(1, static_cast<int32_t>(std::lround(w)));
        const int32_t height = std::max(1, static_cast<int32_t>(std::lround(h)));

        // Clamp integer bounding box to the valid image bounds for UI drawing.
        const cv::Rect clamped_box =
            cv::Rect(x, y, width, height) &
            cv::Rect(0, 0, frame_size.width, frame_size.height);
        if (clamped_box.width <= 0 || clamped_box.height <= 0) {
            continue;
        }

        candidates.push_back(camera::ConeDetection2d{
            .bbox = camera::ImageRect{
                .x = clamped_box.x,
                .y = clamped_box.y,
                .width = clamped_box.width,
                .height = clamped_box.height
            },
            .base_uv = base_uv,
            .color = map_model_class_id(best_class, config),
            .confidence = best_score
        });
    }

    return candidates;
}

// Assigns sequential 1-based DetectionIds to surviving detections.
[[nodiscard]] static std::vector<camera::ConeDetection2d> with_assigned_detection_ids(
    std::vector<camera::ConeDetection2d> detections
) noexcept {
    for (size_t i = 0; i < detections.size(); ++i) {
        detections[i].id = utils::DetectionId{static_cast<uint64_t>(i + 1)};
    }
    return detections;
}

// Creates ONNX Runtime session options with thread count and full graph optimizations.
static Ort::SessionOptions make_session_options(int32_t num_threads) {
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(num_threads);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    return opts;
}

struct YoloConeDetector::Impl {
    struct LetterboxTransform {
        float scale{1.0f};
        int32_t pad_x{0};
        int32_t pad_y{0};
    };

    explicit Impl(const YoloConeDetectorConfig& cfg)
        : config(cfg),
          env(ORT_LOGGING_LEVEL_WARNING, "vslam_yolo_cone_detector"),
          session_options(make_session_options(cfg.num_threads)),
          session(this->env, this->config.model_path.c_str(), this->session_options),
          memory_info(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
          letterboxed_bgr(
              cfg.input_size,
              cfg.input_size,
              CV_8UC3,
              cv::Scalar(
                  cfg.letterbox_fill_gray,
                  cfg.letterbox_fill_gray,
                  cfg.letterbox_fill_gray
              )
          ),
          input_tensor_values(
              static_cast<size_t>(3 * cfg.input_size * cfg.input_size),
              0.0f
          ) {}

    [[nodiscard]] LetterboxTransform preprocess_letterbox(const cv::Mat& frame_bgr);

    YoloConeDetectorConfig config;
    Ort::Env env;
    Ort::SessionOptions session_options;
    Ort::Session session;
    Ort::MemoryInfo memory_info;
    cv::Mat letterboxed_bgr;
    std::vector<float> input_tensor_values;
};

YoloConeDetector::YoloConeDetector(const YoloConeDetectorConfig& config)
    : impl_(std::make_unique<Impl>(config)) {}

YoloConeDetector::~YoloConeDetector() = default;
YoloConeDetector::YoloConeDetector(YoloConeDetector&&) noexcept = default;
YoloConeDetector& YoloConeDetector::operator=(YoloConeDetector&&) noexcept = default;

YoloConeDetector::Impl::LetterboxTransform YoloConeDetector::Impl::preprocess_letterbox(
    const cv::Mat& frame_bgr
) {
    // Compute uniform letterbox scale factor and centered padding:
    // $$ s = \min\left(\frac{S}{W}, \frac{S}{H}\right), \quad p_x = \left\lfloor \frac{S - \text{round}(W s)}{2} \right\rfloor, \quad p_y = \left\lfloor \frac{S - \text{round}(H s)}{2} \right\rfloor $$
    const int32_t target_size = this->config.input_size;
    const float scale = std::min(
        static_cast<float>(target_size) / static_cast<float>(frame_bgr.cols),
        static_cast<float>(target_size) / static_cast<float>(frame_bgr.rows)
    );

    const int32_t new_w = std::clamp(
        static_cast<int32_t>(std::lround(static_cast<float>(frame_bgr.cols) * scale)),
        1,
        target_size
    );
    const int32_t new_h = std::clamp(
        static_cast<int32_t>(std::lround(static_cast<float>(frame_bgr.rows) * scale)),
        1,
        target_size
    );
    const int32_t pad_x = (target_size - new_w) / 2;
    const int32_t pad_y = (target_size - new_h) / 2;

    // Ensure the input is 3-channel 8-bit BGR so cv::resize writes directly into the letterbox ROI.
    cv::Mat bgr_u8;
    if (frame_bgr.type() == CV_8UC3) {
        bgr_u8 = frame_bgr;
    } else if (frame_bgr.type() == CV_8UC4) {
        cv::cvtColor(frame_bgr, bgr_u8, cv::COLOR_BGRA2BGR);
    } else if (frame_bgr.type() == CV_8UC1) {
        cv::cvtColor(frame_bgr, bgr_u8, cv::COLOR_GRAY2BGR);
    } else {
        frame_bgr.convertTo(bgr_u8, CV_8U);
        if (bgr_u8.channels() == 4) {
            cv::cvtColor(bgr_u8, bgr_u8, cv::COLOR_BGRA2BGR);
        } else if (bgr_u8.channels() == 1) {
            cv::cvtColor(bgr_u8, bgr_u8, cv::COLOR_GRAY2BGR);
        }
    }

    // Reset letterbox canvas to configured neutral gray and resize input into centered ROI.
    this->letterboxed_bgr.setTo(cv::Scalar(
        this->config.letterbox_fill_gray,
        this->config.letterbox_fill_gray,
        this->config.letterbox_fill_gray
    ));
    cv::Mat roi = this->letterboxed_bgr(
        cv::Rect(pad_x, pad_y, new_w, new_h)
    );
    cv::resize(
        bgr_u8,
        roi,
        cv::Size(new_w, new_h),
        0.0,
        0.0,
        cv::INTER_LINEAR
    );

    // Convert packed BGR [0..255] pixels into planar NCHW RGB [0.0..1.0] floats:
    // $$ I_{\text{NCHW}}(c, y, x) = \frac{1}{255}\, I_{\text{BGR}}(y, x, 2 - c) $$
    const size_t plane_size =
        static_cast<size_t>(target_size) * static_cast<size_t>(target_size);
    float* r_plane = this->input_tensor_values.data();
    float* g_plane = r_plane + plane_size;
    float* b_plane = g_plane + plane_size;
    constexpr float inv_255 = 1.0f / 255.0f;

    for (int32_t y = 0; y < target_size; ++y) {
        const uint8_t* row_ptr = this->letterboxed_bgr.ptr<uint8_t>(y);
        const size_t row_offset =
            static_cast<size_t>(y) * static_cast<size_t>(target_size);
        for (int32_t x = 0; x < target_size; ++x) {
            const size_t px_idx = row_offset + static_cast<size_t>(x);
            const size_t bgr_idx = static_cast<size_t>(x) * 3;
            b_plane[px_idx] = static_cast<float>(row_ptr[bgr_idx + 0]) * inv_255;
            g_plane[px_idx] = static_cast<float>(row_ptr[bgr_idx + 1]) * inv_255;
            r_plane[px_idx] = static_cast<float>(row_ptr[bgr_idx + 2]) * inv_255;
        }
    }

    return Impl::LetterboxTransform{
        .scale = scale,
        .pad_x = pad_x,
        .pad_y = pad_y
    };
}

std::vector<camera::ConeDetection2d> YoloConeDetector::detect(const cv::Mat& frame_bgr) {
    if (frame_bgr.empty() || !this->impl_) {
        return {};
    }

    Impl& d = *this->impl_;

    // Letterbox the input image and populate the normalized NCHW tensor buffer.
    const Impl::LetterboxTransform letterbox = d.preprocess_letterbox(frame_bgr);

    // Wrap the pre-allocated float buffer into an Ort::Value tensor of shape [1, 3, H, W].
    const std::array<int64_t, 4> input_shape = {
        1,
        3,
        static_cast<int64_t>(d.config.input_size),
        static_cast<int64_t>(d.config.input_size)
    };

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        d.memory_info,
        d.input_tensor_values.data(),
        d.input_tensor_values.size(),
        input_shape.data(),
        input_shape.size()
    );

    // Execute ONNX Runtime forward pass.
    const std::array<const char*, 1> input_names = {d.config.input_tensor_name.c_str()};
    const std::array<const char*, 1> output_names = {d.config.output_tensor_name.c_str()};

    std::vector<Ort::Value> output_tensors = d.session.Run(
        Ort::RunOptions{nullptr},
        input_names.data(),
        &input_tensor,
        input_names.size(),
        output_names.data(),
        output_names.size()
    );

    if (output_tensors.empty()) {
        return {};
    }

    // Validate output tensor element type and dimensions [1, 4 + num_classes, num_anchors].
    const Ort::TensorTypeAndShapeInfo shape_info =
        output_tensors[0].GetTensorTypeAndShapeInfo();
    const std::vector<int64_t> out_shape = shape_info.GetShape();
    if (shape_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        out_shape.size() != 3 || out_shape[0] != 1 ||
        out_shape[1] < 5 || out_shape[2] <= 0) {
        return {};
    }

    const size_t num_channels = static_cast<size_t>(out_shape[1]);
    const size_t num_classes = num_channels - 4;
    const size_t num_anchors = static_cast<size_t>(out_shape[2]);
    const float* out_data = output_tensors[0].GetTensorData<float>();

    const std::vector<camera::ConeDetection2d> candidates = decode_yolo_candidates(
        out_data,
        num_classes,
        num_anchors,
        letterbox.scale,
        letterbox.pad_x,
        letterbox.pad_y,
        frame_bgr.size(),
        d.config
    );

    std::vector<camera::ConeDetection2d> detections = suppress_non_maxima(
        candidates,
        d.config.nms_iou_threshold
    );

    return with_assigned_detection_ids(std::move(detections));
}

} // namespace perception

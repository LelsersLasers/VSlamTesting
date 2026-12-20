#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <utility>

#include <opencv2/core.hpp>

#include "pipeline/vslam_pipeline.hpp"
#include "ui/frame_snapshot.hpp"
#include "utils/latency_stats.hpp"

namespace pipeline {

// Stateless helper converting domain odometry/map/loop-closure/SLAM/planning results into a pure UI SlamFrameData DTO.
[[nodiscard]] ui::SlamFrameData build_slam_frame_data(
    uint64_t frame_index,
    const odometry::OdometryResult& odom_in,
    const std::vector<tracking::ConeTrack>& tracks,
    std::span<const mapping::GlobalLandmark> landmarks = {},
    const mapping::GlobalMapResult& map_res = {},
    const loop_closure::LoopClosureResult& lc = {},
    const estimator::SlamBackendResult& slam_res = {},
    const std::vector<odometry::TrajectoryNode>& raw_trajectory = {},
    const planning::TrackReconstructionResult& track_reconstruction = {},
    uint32_t max_coasting_frames = 2,
    std::shared_ptr<const ui::UiClosureCorrection> cached_closure = nullptr,
    ui::UiLatencySnapshot latency = {}
);

// Stateful converter translating domain PipelineStepResult + VslamPipeline state into pure UI DTO snapshots,
// caching immutable loop-closure correction overlays to avoid per-frame deep copies.
class UiSnapshotBuilder {
public:
    UiSnapshotBuilder() = default;

    // Resets cached closure-correction pointers when the pipeline resets.
    void reset() noexcept;

    // Builds immutable VisionFrameData and SlamFrameData DTOs ready for lock-free/pointer-swap UI publication.
    [[nodiscard]] std::pair<std::shared_ptr<const ui::VisionFrameData>,
                            std::shared_ptr<const ui::SlamFrameData>>
    build(
        const cv::Mat& original_bgr,
        cv::Mat detections_bgr,
        utils::SteadyTimePoint frame_captured_at,
        double overlay_ms,
        const PipelineStepResult& step_res,
        const VslamPipeline& pipeline,
        uint32_t max_coasting_frames
    );

private:
    const estimator::LoopClosureCorrectionSnapshot* cached_closure_source_{nullptr};
    std::shared_ptr<const ui::UiClosureCorrection> cached_closure_ui_{
        ui::empty_ui_closure_correction()
    };
};

} // namespace pipeline

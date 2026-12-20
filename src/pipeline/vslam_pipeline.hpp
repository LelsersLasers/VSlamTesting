#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include <opencv2/core.hpp>

#include "camera/camera_calibration.hpp"
#include "camera/ground_projector.hpp"
#include "estimator/slam_backend.hpp"
#include "loop_closure/loop_closer.hpp"
#include "mapping/global_cone_map.hpp"
#include "odometry/monocular_odometry.hpp"
#include "perception/roi_mask.hpp"
#include "perception/yolo_cone_detector.hpp"
#include "pipeline/latency_monitor.hpp"
#include "planning/track_reconstructor.hpp"
#include "tracking/cone_tracker.hpp"
#include "utils/ids.hpp"
#include "utils/latency_stats.hpp"
#include "utils/quantities.hpp"

namespace pipeline {

// Aggregated subsystem configurations required to construct a VslamPipeline (independent of YAML/config I/O).
struct VslamPipelineConfig {
    perception::YoloConeDetectorConfig yolo_detector{};
    camera::UncertaintyConfig local_mapper{};
    tracking::ConeTrackerConfig cone_tracker{};
    odometry::OdometryConfig odometry{};
    mapping::GlobalMapConfig global_map{};
    loop_closure::LoopClosureConfig loop_closure{};
    estimator::SlamBackendConfig slam_backend{};
    planning::TrackReconstructorConfig track_reconstructor{};
    size_t latency_window_frames{120};
};

// Complete per-frame output produced by a single VslamPipeline step.
struct PipelineStepResult {
    utils::FrameIndex frame_index{};
    FrameTimings timings{};

    cv::Mat masked_frame{};
    std::vector<camera::ConeDetection2d> detections{};
    std::vector<camera::LocalConeObservation> local_observations{};
    tracking::TrackingResult tracking{};
    odometry::OdometryResult raw_odometry{};
    odometry::OdometryResult predicted_odometry{};
    mapping::GlobalMapResult map{};
    loop_closure::LoopClosureResult loop_closure{};
    estimator::SlamBackendResult slam{};
    planning::TrackReconstructionResult track_reconstruction{};
};

// Single authoritative coordinator for the online Visual SLAM pipeline:
// ROI mask -> YoloConeDetector -> GroundProjector -> ConeTracker -> MonocularOdometry ->
// SlamBackend::predict_odometry -> step_map_with_loop_closure -> SlamBackend::update ->
// GlobalConeMap::sync_optimized_landmarks -> TrackReconstructor.
class VslamPipeline {
public:
    // Online constructor eagerly initializing YoloConeDetector from config.yolo_detector.
    VslamPipeline(
        const camera::CameraCalibration& calibration,
        const perception::RoiConfig& roi_config,
        const VslamPipelineConfig& config = {}
    );

    // Headless factory omitting YoloConeDetector initialization for synthetic step_with_observations() use.
    [[nodiscard]] static VslamPipeline create_without_detector(
        const camera::CameraCalibration& calibration,
        const perception::RoiConfig& roi_config,
        const VslamPipelineConfig& config = {}
    );

    // Resets all stateful subsystems (tracker, odometry, map, loop closer, SLAM backend, track reconstructor).
    void reset() noexcept;

    // Runs the full perception -> tracking -> odometry -> mapping/loop-closure -> SLAM -> planning step.
    [[nodiscard]] PipelineStepResult step(
        const cv::Mat& frame_bgr,
        utils::FrameIndex frame_index,
        utils::Duration dt,
        bool reconstruct_track = true
    );

    // Headless entrypoint bypassing image masking and 2D detection, stepping from pre-projected observations.
    [[nodiscard]] PipelineStepResult step_with_observations(
        const std::vector<camera::LocalConeObservation>& local_observations,
        utils::FrameIndex frame_index,
        utils::Duration dt,
        bool reconstruct_track = true
    );

    [[nodiscard]] const perception::RoiMask& roi_mask() const noexcept {
        return this->roi_mask_;
    }

    [[nodiscard]] const camera::GroundProjector& ground_projector() const noexcept {
        return this->ground_projector_;
    }

    [[nodiscard]] const std::vector<mapping::GlobalLandmark>& landmarks() const noexcept {
        return this->global_cone_map_.landmarks();
    }

    [[nodiscard]] const std::vector<odometry::TrajectoryNode>& raw_trajectory() const noexcept {
        return this->monocular_odometry_.trajectory();
    }

    [[nodiscard]] const estimator::SlamBackend& slam_backend() const noexcept {
        return this->slam_backend_;
    }

    [[nodiscard]] const planning::TrackReconstructor& track_reconstructor() const noexcept {
        return this->track_reconstructor_;
    }

    [[nodiscard]] const PipelineLatencyMonitor& latency_monitor() const noexcept {
        return this->latency_monitor_;
    }

    [[nodiscard]] PipelineLatencySummary latency_summary() const {
        return this->latency_monitor_.summary();
    }

private:
    struct NoDetectorTag {};

    VslamPipeline(
        const camera::CameraCalibration& calibration,
        const perception::RoiConfig& roi_config,
        const VslamPipelineConfig& config,
        NoDetectorTag
    );

    void step_odometry_and_map(
        utils::FrameIndex frame_index,
        utils::Duration dt,
        utils::StageClock& clock,
        PipelineStepResult& result
    );

    void step_optimization(utils::StageClock& clock, PipelineStepResult& result);

    void step_track_planning(
        bool reconstruct_track,
        utils::StageClock& clock,
        PipelineStepResult& result
    );

    void step_backend_and_record_latency(
        utils::FrameIndex frame_index,
        utils::Duration dt,
        bool reconstruct_track,
        utils::StageClock& clock,
        PipelineStepResult& result
    );

    perception::RoiMask roi_mask_;
    std::optional<perception::YoloConeDetector> detector_{};
    camera::GroundProjector ground_projector_;
    tracking::ConeTracker cone_tracker_;
    odometry::MonocularOdometry monocular_odometry_;
    mapping::GlobalConeMap global_cone_map_;
    loop_closure::LoopCloser loop_closer_;
    estimator::SlamBackend slam_backend_;
    planning::TrackReconstructor track_reconstructor_;
    planning::TrackReconstructionResult latest_track_reconstruction_{};
    PipelineLatencyMonitor latency_monitor_;
};

} // namespace pipeline

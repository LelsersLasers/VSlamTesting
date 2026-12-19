#include "pipeline/vslam_pipeline.hpp"

#include <chrono>
#include <stdexcept>
#include <utility>

#include "pipeline/planning_adapter.hpp"

namespace pipeline {

VslamPipeline::VslamPipeline(
    const camera::CameraCalibration& calibration,
    const perception::RoiConfig& roi_config,
    const VslamPipelineConfig& config
)
    : roi_mask_(roi_config),
      detector_(std::in_place, config.yolo_detector),
      ground_projector_(calibration, config.local_mapper),
      cone_tracker_(calibration, config.cone_tracker),
      monocular_odometry_(calibration, config.odometry),
      global_cone_map_(calibration, config.global_map, this->roi_mask_),
      loop_closer_(config.loop_closure),
      slam_backend_(config.slam_backend),
      track_reconstructor_(config.track_reconstructor) {}

VslamPipeline::VslamPipeline(
    const camera::CameraCalibration& calibration,
    const perception::RoiConfig& roi_config,
    const VslamPipelineConfig& config,
    NoDetectorTag
)
    : roi_mask_(roi_config),
      detector_(std::nullopt),
      ground_projector_(calibration, config.local_mapper),
      cone_tracker_(calibration, config.cone_tracker),
      monocular_odometry_(calibration, config.odometry),
      global_cone_map_(calibration, config.global_map, this->roi_mask_),
      loop_closer_(config.loop_closure),
      slam_backend_(config.slam_backend),
      track_reconstructor_(config.track_reconstructor) {}

VslamPipeline VslamPipeline::create_without_detector(
    const camera::CameraCalibration& calibration,
    const perception::RoiConfig& roi_config,
    const VslamPipelineConfig& config
) {
    return VslamPipeline(calibration, roi_config, config, NoDetectorTag{});
}

void VslamPipeline::reset() noexcept {
    this->cone_tracker_.reset();
    this->monocular_odometry_.reset();
    this->global_cone_map_.reset();
    this->loop_closer_.reset();
    this->slam_backend_.reset();
    this->latest_track_reconstruction_ = planning::TrackReconstructionResult{};
}

void VslamPipeline::step_slam_and_planning(
    utils::FrameIndex frame_index,
    utils::Duration dt,
    bool reconstruct_track,
    PipelineStepResult& result
) {
    const auto slam_start = std::chrono::steady_clock::now();

    result.raw_odometry =
        this->monocular_odometry_.update(result.tracking.tracks, frame_index, dt);
    result.predicted_odometry =
        this->slam_backend_.predict_odometry(result.raw_odometry);

    loop_closure::MapLoopClosureStepResult map_lc_res =
        loop_closure::step_map_with_loop_closure(
            this->global_cone_map_,
            this->loop_closer_,
            result.tracking.tracks,
            result.predicted_odometry
        );
    result.map = std::move(map_lc_res.map);
    result.loop_closure = std::move(map_lc_res.loop_closure);

    result.slam = this->slam_backend_.update(
        this->monocular_odometry_.trajectory(),
        this->global_cone_map_.landmarks(),
        result.loop_closure
    );
    if (result.slam.diagnostics.optimized_this_frame) {
        this->global_cone_map_.sync_optimized_landmarks(
            result.slam.optimized_landmarks,
            result.slam.optimized_trajectory
        );
    }

    if (reconstruct_track) {
        const auto& active_trajectory = !result.slam.optimized_trajectory.empty()
            ? result.slam.optimized_trajectory
            : this->monocular_odometry_.trajectory();
        const geometry::Pose2d current_track_pose = !active_trajectory.empty()
            ? active_trajectory.back().world_from_vehicle
            : result.predicted_odometry.current_pose;
        const bool open_track_with_local_tracks =
            !result.loop_closure.diagnostics.lap_completed &&
            !result.tracking.tracks.empty();
        const bool should_reconstruct_track =
            result.slam.diagnostics.optimized_this_frame ||
            result.map.diagnostics.newly_confirmed_count > 0 ||
            result.map.diagnostics.new_landmarks_count > 0 ||
            result.map.diagnostics.matched_count > 0 ||
            open_track_with_local_tracks ||
            this->latest_track_reconstruction_.boundary_cones.empty();

        if (should_reconstruct_track) {
            const planning::TrackReconstructionInput planning_input = build_planning_input(
                this->global_cone_map_.landmarks(),
                active_trajectory,
                result.loop_closure,
                result.tracking.tracks,
                current_track_pose,
                this->track_reconstructor_.config()
            );
            this->latest_track_reconstruction_ =
                this->track_reconstructor_.reconstruct(planning_input);
        }
        result.track_reconstruction = this->latest_track_reconstruction_;
    }

    const auto slam_end = std::chrono::steady_clock::now();
    result.slam_ms =
        std::chrono::duration<double, std::milli>(slam_end - slam_start).count();
    result.frame_index = result.predicted_odometry.frame_index;
}

PipelineStepResult VslamPipeline::step(
    const cv::Mat& frame_bgr,
    utils::FrameIndex frame_index,
    utils::Duration dt,
    bool reconstruct_track
) {
    if (!this->detector_.has_value()) {
        throw std::logic_error(
            "VslamPipeline::step() called on a pipeline created without a YoloConeDetector."
        );
    }

    PipelineStepResult result;
    const auto vision_start = std::chrono::steady_clock::now();

    result.masked_frame = this->roi_mask_.apply(frame_bgr);
    result.detections = this->detector_->detect(result.masked_frame);
    result.local_observations = this->ground_projector_.project(result.detections);
    result.tracking =
        this->cone_tracker_.update(result.local_observations, frame_index, dt);

    const auto vision_end = std::chrono::steady_clock::now();
    result.vision_ms =
        std::chrono::duration<double, std::milli>(vision_end - vision_start).count();

    this->step_slam_and_planning(frame_index, dt, reconstruct_track, result);
    return result;
}

PipelineStepResult VslamPipeline::step_with_observations(
    const std::vector<camera::LocalConeObservation>& local_observations,
    utils::FrameIndex frame_index,
    utils::Duration dt,
    bool reconstruct_track
) {
    PipelineStepResult result;
    const auto vision_start = std::chrono::steady_clock::now();

    result.local_observations = local_observations;
    result.tracking =
        this->cone_tracker_.update(result.local_observations, frame_index, dt);

    const auto vision_end = std::chrono::steady_clock::now();
    result.vision_ms =
        std::chrono::duration<double, std::milli>(vision_end - vision_start).count();

    this->step_slam_and_planning(frame_index, dt, reconstruct_track, result);
    return result;
}

} // namespace pipeline

#include "pipeline/vslam_pipeline.hpp"

#include <algorithm>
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
      track_reconstructor_(config.track_reconstructor),
      latency_monitor_(config.latency_window_frames) {}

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
      track_reconstructor_(config.track_reconstructor),
      latency_monitor_(config.latency_window_frames) {}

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
    this->latency_monitor_.reset();
}

void VslamPipeline::step_odometry_and_map(
    utils::FrameIndex frame_index,
    utils::Duration dt,
    utils::StageClock& clock,
    PipelineStepResult& result
) {
    result.raw_odometry =
        this->monocular_odometry_.update(result.tracking.tracks, frame_index, dt);
    result.predicted_odometry =
        this->slam_backend_.predict_odometry(result.raw_odometry);
    result.timings.odometry_ms = clock.lap_ms();

    loop_closure::MapLoopClosureStepResult map_lc_res =
        loop_closure::step_map_with_loop_closure(
            this->global_cone_map_,
            this->loop_closer_,
            result.tracking.tracks,
            result.predicted_odometry
        );
    result.map = std::move(map_lc_res.map);
    result.loop_closure = std::move(map_lc_res.loop_closure);

    if (result.loop_closure.is_relocalizing) {
        this->monocular_odometry_.mark_latest_node_unlocalized();
        result.predicted_odometry = result.loop_closure.aligned_odometry;
    } else if (result.loop_closure.relocalized_from_tracking_loss ||
               (result.loop_closure.aligned_odometry.latest_node.has_value() &&
                result.loop_closure.aligned_odometry.latest_node->odometry_chain_broken &&
                result.loop_closure.aligned_odometry.estimator_state !=
                    odometry::EstimatorState::Lost)) {
        this->monocular_odometry_.apply_relocalized_pose(
            result.loop_closure.aligned_odometry.current_pose,
            result.loop_closure.aligned_odometry.current_pose_covariance
        );
        result.predicted_odometry = result.loop_closure.aligned_odometry;
    }

    result.timings.map_association_ms = clock.lap_ms();
}

void VslamPipeline::step_optimization(utils::StageClock& clock, PipelineStepResult& result) {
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
    result.timings.optimized_this_frame = result.slam.diagnostics.optimized_this_frame;
    result.timings.optimization_ms = clock.lap_ms();
}

void VslamPipeline::step_track_planning(
    bool reconstruct_track,
    utils::StageClock& clock,
    PipelineStepResult& result
) {
    if (!reconstruct_track) {
        result.timings.reconstructed_track_this_frame = false;
        result.timings.planning_ms = 0.0;
        (void)clock.lap_ms();
        return;
    }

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
        result.timings.reconstructed_track_this_frame = true;
        result.timings.planning_ms = clock.lap_ms();
    } else {
        result.timings.reconstructed_track_this_frame = false;
        result.timings.planning_ms = 0.0;
        (void)clock.lap_ms();
    }
    result.track_reconstruction = this->latest_track_reconstruction_;
}

void VslamPipeline::step_backend_and_record_latency(
    utils::FrameIndex frame_index,
    utils::Duration dt,
    bool reconstruct_track,
    utils::StageClock& clock,
    PipelineStepResult& result
) {
    this->step_odometry_and_map(frame_index, dt, clock, result);
    this->step_optimization(clock, result);
    this->step_track_planning(reconstruct_track, clock, result);

    result.frame_index = result.predicted_odometry.frame_index;
    result.timings.pipeline_ms = clock.total_ms();
    this->latency_monitor_.record(result.frame_index, result.timings);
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
    utils::StageClock clock;

    result.masked_frame = this->roi_mask_.apply(frame_bgr);
    result.detections = this->detector_->detect(result.masked_frame);
    result.local_observations = this->ground_projector_.project(result.detections);
    result.timings.detection_ms = clock.lap_ms();

    result.tracking =
        this->cone_tracker_.update(result.local_observations, frame_index, dt);
    result.timings.tracking_ms = clock.lap_ms();

    this->step_backend_and_record_latency(frame_index, dt, reconstruct_track, clock, result);
    return result;
}

PipelineStepResult VslamPipeline::step_with_observations(
    const std::vector<camera::LocalConeObservation>& local_observations,
    utils::FrameIndex frame_index,
    utils::Duration dt,
    bool reconstruct_track
) {
    PipelineStepResult result;
    result.local_observations = local_observations;

    utils::StageClock clock;
    result.timings.detection_ms = 0.0;
    result.tracking =
        this->cone_tracker_.update(result.local_observations, frame_index, dt);
    result.timings.tracking_ms = clock.lap_ms();

    this->step_backend_and_record_latency(frame_index, dt, reconstruct_track, clock, result);
    return result;
}

} // namespace pipeline

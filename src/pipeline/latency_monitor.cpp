#include "pipeline/latency_monitor.hpp"

namespace pipeline {

PipelineLatencyMonitor::PipelineLatencyMonitor(size_t window_frames)
    : detection_(window_frames),
      tracking_association_(window_frames),
      map_association_(window_frames),
      association_(window_frames),
      odometry_(window_frames),
      optimization_all_(window_frames),
      optimization_solve_(window_frames),
      planning_(window_frames),
      end_to_end_(window_frames) {}

void PipelineLatencyMonitor::record(
    utils::FrameIndex frame_index,
    const FrameTimings& timings
) noexcept {
    this->detection_.record(timings.detection_ms);
    this->tracking_association_.record(timings.tracking_ms);
    this->map_association_.record(timings.map_association_ms);
    this->association_.record(timings.association_ms());
    this->odometry_.record(timings.odometry_ms);
    this->optimization_all_.record(timings.optimization_ms);
    if (timings.optimized_this_frame) {
        this->optimization_solve_.record(timings.optimization_ms);
        this->latest_optimized_frame_index_ = frame_index;
    }
    this->planning_.record(timings.planning_ms);
    if (timings.reconstructed_track_this_frame) {
        this->latest_planned_frame_index_ = frame_index;
    }
    this->end_to_end_.record(timings.pipeline_ms);

    this->optimized_latest_frame_ = timings.optimized_this_frame;
    this->reconstructed_track_latest_frame_ = timings.reconstructed_track_this_frame;
    this->latest_frame_index_ = frame_index;
}

void PipelineLatencyMonitor::reset() noexcept {
    this->detection_.reset();
    this->tracking_association_.reset();
    this->map_association_.reset();
    this->association_.reset();
    this->odometry_.reset();
    this->optimization_all_.reset();
    this->optimization_solve_.reset();
    this->planning_.reset();
    this->end_to_end_.reset();

    this->optimized_latest_frame_ = false;
    this->reconstructed_track_latest_frame_ = false;
    this->latest_frame_index_ = utils::FrameIndex{};
    this->latest_optimized_frame_index_ = utils::FrameIndex{};
    this->latest_planned_frame_index_ = utils::FrameIndex{};
}

PipelineLatencySummary PipelineLatencyMonitor::summary() const {
    const utils::LatencyStats e2e = this->end_to_end_.stats();
    return PipelineLatencySummary{
        .detection = this->detection_.stats(),
        .tracking_association = this->tracking_association_.stats(),
        .map_association = this->map_association_.stats(),
        .association = this->association_.stats(),
        .odometry = this->odometry_.stats(),
        .optimization_all = this->optimization_all_.stats(),
        .optimization_solve = this->optimization_solve_.stats(),
        .planning = this->planning_.stats(),
        .end_to_end = e2e,
        .optimized_latest_frame = this->optimized_latest_frame_,
        .reconstructed_track_latest_frame = this->reconstructed_track_latest_frame_,
        .total_frames = e2e.total_samples,
        .window_frames = e2e.window_samples,
        .latest_frame_index = this->latest_frame_index_,
        .latest_optimized_frame_index = this->latest_optimized_frame_index_,
        .latest_planned_frame_index = this->latest_planned_frame_index_
    };
}

} // namespace pipeline

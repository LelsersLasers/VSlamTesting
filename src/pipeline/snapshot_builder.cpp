#include "pipeline/snapshot_builder.hpp"

#include <algorithm>
#include <chrono>
#include <unordered_set>
#include <utility>
#include <vector>

#include "geometry/frames.hpp"
#include "loop_closure/loop_closer.hpp"
#include "odometry/monocular_odometry.hpp"
#include "planning/track_reconstructor.hpp"

namespace pipeline {

namespace {

[[nodiscard]] constexpr ui::UiTrackState to_ui_track_state(tracking::TrackState s) noexcept {
    switch (s) {
        case tracking::TrackState::Tentative: return ui::UiTrackState::Tentative;
        case tracking::TrackState::Confirmed: return ui::UiTrackState::Confirmed;
        case tracking::TrackState::Lost:      return ui::UiTrackState::Lost;
    }
    return ui::UiTrackState::Tentative;
}

[[nodiscard]] constexpr ui::UiLandmarkStatus to_ui_landmark_status(
    mapping::LandmarkStatus s
) noexcept {
    switch (s) {
        case mapping::LandmarkStatus::Tentative: return ui::UiLandmarkStatus::Tentative;
        case mapping::LandmarkStatus::Confirmed: return ui::UiLandmarkStatus::Confirmed;
        case mapping::LandmarkStatus::Rejected:  return ui::UiLandmarkStatus::Rejected;
    }
    return ui::UiLandmarkStatus::Tentative;
}

[[nodiscard]] constexpr ui::UiEstimatorStateKind to_ui_estimator_state(
    odometry::EstimatorState s
) noexcept {
    switch (s) {
        case odometry::EstimatorState::Initializing: return ui::UiEstimatorStateKind::Initializing;
        case odometry::EstimatorState::Tracking:     return ui::UiEstimatorStateKind::Tracking;
        case odometry::EstimatorState::Degraded:     return ui::UiEstimatorStateKind::Degraded;
        case odometry::EstimatorState::Lost:         return ui::UiEstimatorStateKind::Lost;
    }
    return ui::UiEstimatorStateKind::Initializing;
}

[[nodiscard]] std::vector<ui::UiTrajectoryNode> convert_trajectory(
    const std::vector<odometry::TrajectoryNode>& nodes
) {
    std::vector<ui::UiTrajectoryNode> out;
    out.reserve(nodes.size());
    for (const odometry::TrajectoryNode& node : nodes) {
        out.push_back(ui::UiTrajectoryNode{
            .pose_id = node.pose_id,
            .frame_index = node.frame_index.value,
            .world_from_vehicle = node.world_from_vehicle,
            .smoothed_speed = node.smoothed_speed,
            .pose_observable = node.pose_observable
        });
    }
    return out;
}

[[nodiscard]] ui::UiTrackRenderData convert_track(
    const planning::TrackReconstructionResult& recon
) {
    ui::UiTrackRenderData out{};
    out.is_closed_loop = recon.is_closed_loop;
    out.total_arc_length = recon.spline.total_arc_length;
    out.local_extension_cones_count = recon.diagnostics.local_extension_cones_count;

    out.left_boundary.reserve(recon.left_boundary.size());
    for (const planning::BoundaryCone& c : recon.left_boundary) {
        out.left_boundary.push_back(c.position);
    }

    out.right_boundary.reserve(recon.right_boundary.size());
    for (const planning::BoundaryCone& c : recon.right_boundary) {
        out.right_boundary.push_back(c.position);
    }

    out.outlier_positions.reserve(recon.outlier_cones.size());
    for (const planning::BoundaryCone& c : recon.outlier_cones) {
        out.outlier_positions.push_back(c.position);
    }

    out.centerline_points = recon.centerline_points;

    out.gates.reserve(recon.selected_waypoints.size());
    for (const planning::CenterlineWaypoint& wp : recon.selected_waypoints) {
        if (wp.left_cone_position.has_value() && wp.right_cone_position.has_value()) {
            out.gates.push_back(ui::UiTrackGate{
                .left_position = *wp.left_cone_position,
                .right_position = *wp.right_cone_position
            });
        }
    }

    out.corridor_samples.reserve(recon.boundary_corridor.samples.size());
    for (const planning::CorridorSamplePoint& cs : recon.boundary_corridor.samples) {
        out.corridor_samples.push_back(ui::UiTrackCorridorSample{
            .left_position = cs.left_position,
            .right_position = cs.right_position,
            .left_gap_bridged = cs.left_gap_bridged,
            .right_gap_bridged = cs.right_gap_bridged
        });
    }

    out.spline_samples.reserve(recon.spline.samples.size());
    for (const planning::SplineSamplePoint& sp : recon.spline.samples) {
        out.spline_samples.push_back(ui::UiTrackSplineSample{
            .position = sp.position,
            .arc_length = sp.arc_length,
            .heading = sp.heading
        });
    }

    return out;
}

[[nodiscard]] std::shared_ptr<const ui::UiClosureCorrection> convert_closure_correction(
    const estimator::LoopClosureCorrectionSnapshot* corr_src
) {
    if (corr_src == nullptr || !corr_src->has_correction) {
        return ui::empty_ui_closure_correction();
    }
    auto converted = std::make_shared<ui::UiClosureCorrection>();
    converted->has_correction = corr_src->has_correction;
    converted->closure_frame_index = corr_src->closure_frame_index;
    converted->pose_translation_correction = corr_src->pose_translation_correction;
    converted->pose_yaw_correction = corr_src->pose_yaw_correction;
    converted->before_trajectory_positions = corr_src->before_trajectory_positions;
    converted->landmark_corrections.reserve(corr_src->landmark_corrections.size());
    for (const estimator::LandmarkCorrectionVector& lmc : corr_src->landmark_corrections) {
        converted->landmark_corrections.push_back(ui::UiLandmarkShift{
            .before_position = lmc.before_position,
            .after_position = lmc.after_position
        });
    }
    return converted;
}

[[nodiscard]] ui::UiLatencySnapshot convert_latency_summary(
    const PipelineLatencySummary& summary,
    double overlay_and_snapshot_ms
) noexcept {
    return ui::UiLatencySnapshot{
        .detection = summary.detection,
        .tracking_association = summary.tracking_association,
        .map_association = summary.map_association,
        .association = summary.association,
        .odometry = summary.odometry,
        .optimization_all = summary.optimization_all,
        .optimization_solve = summary.optimization_solve,
        .planning = summary.planning,
        .pipeline_e2e = summary.end_to_end,
        .overlay_and_snapshot_ms = std::max(0.0, overlay_and_snapshot_ms),
        .frame_budget_ms = summary.latest_frame_budget_ms,
        .optimized_this_frame = summary.optimized_latest_frame,
        .reconstructed_track_this_frame = summary.reconstructed_track_latest_frame,
        .total_frames = summary.total_frames,
        .window_frames = summary.window_frames,
        .window_overrun_count = summary.window_overrun_count,
        .total_overrun_count = summary.total_overrun_count,
        .latest_optimized_frame = summary.latest_optimized_frame_index.value,
        .latest_planned_frame = summary.latest_planned_frame_index.value
    };
}

} // namespace

ui::SlamFrameData build_slam_frame_data(
    uint64_t frame_index,
    const odometry::OdometryResult& odom_in,
    const std::vector<tracking::ConeTrack>& tracks,
    std::span<const mapping::GlobalLandmark> landmarks,
    const mapping::GlobalMapResult& map_res,
    const loop_closure::LoopClosureResult& lc,
    const estimator::SlamBackendResult& slam_res,
    const std::vector<odometry::TrajectoryNode>& raw_trajectory,
    const planning::TrackReconstructionResult& track_reconstruction,
    uint32_t max_coasting_frames,
    std::shared_ptr<const ui::UiClosureCorrection> cached_closure,
    ui::UiLatencySnapshot latency
) {
    ui::SlamFrameData slam_ui{};
    slam_ui.frame_index = frame_index;
    slam_ui.latency = std::move(latency);

    geometry::Pose2d current_pose = odom_in.current_pose;
    geometry::WorldPoseCovariance3d current_pose_cov = odom_in.current_pose_covariance;
    std::optional<utils::Speed> smoothed_speed = odom_in.smoothed_speed;
    std::optional<utils::AngularSpeed> smoothed_yaw_rate = odom_in.smoothed_yaw_rate;

    if (!slam_res.optimized_trajectory.empty()) {
        const odometry::TrajectoryNode& latest_opt = slam_res.optimized_trajectory.back();
        current_pose = slam_res.current_pose;
        current_pose_cov = slam_res.current_pose_covariance;
        if (smoothed_speed.has_value()) {
            smoothed_speed = latest_opt.smoothed_speed;
        }
        if (smoothed_yaw_rate.has_value()) {
            smoothed_yaw_rate = latest_opt.smoothed_yaw_rate;
        }
    }

    slam_ui.current_pose = current_pose;
    slam_ui.current_pose_covariance = current_pose_cov;

    if (!slam_res.optimized_trajectory.empty()) {
        slam_ui.optimized_trajectory = convert_trajectory(slam_res.optimized_trajectory);
    } else if (!raw_trajectory.empty()) {
        slam_ui.optimized_trajectory = convert_trajectory(raw_trajectory);
    } else if (odom_in.latest_node.has_value()) {
        slam_ui.optimized_trajectory = convert_trajectory({*odom_in.latest_node});
    }

    slam_ui.raw_odometry_positions.reserve(raw_trajectory.size());
    for (const odometry::TrajectoryNode& raw_node : raw_trajectory) {
        slam_ui.raw_odometry_positions.push_back(raw_node.world_from_vehicle.translation);
    }

    // Only project active local tracks into world coordinates when no global landmarks exist yet
    // (global_map_panel only draws current_world_cones as a cold-start fallback when landmarks.empty()).
    if (landmarks.empty()) {
        const std::unordered_set<utils::TrackId> inlier_ids(
            odom_in.latest_registration.inlier_track_ids.begin(),
            odom_in.latest_registration.inlier_track_ids.end()
        );
        const geometry::WorldPoseCovariance3d world_step_pose_cov =
            odom_in.latest_node.has_value()
                ? geometry::rotate_pose_covariance_to_world(
                      current_pose,
                      odom_in.latest_node->relative_covariance
                  )
                : (odom_in.latest_registration.is_accepted()
                       ? geometry::rotate_pose_covariance_to_world(
                             current_pose,
                             odom_in.latest_registration.covariance
                         )
                       : geometry::WorldPoseCovariance3d::zero());

        slam_ui.current_world_cones.reserve(tracks.size());
        for (const tracking::ConeTrack& tr : tracks) {
            if (tr.missed_frames > max_coasting_frames) {
                continue;
            }
            slam_ui.current_world_cones.push_back(ui::UiWorldCone{
                .track_id = tr.id,
                .state = to_ui_track_state(tr.state),
                .color = tr.color,
                .world_position = current_pose.transform_point(tr.position),
                .world_covariance = geometry::propagate_point_covariance(
                    current_pose,
                    world_step_pose_cov,
                    tr.position,
                    tr.position_covariance()
                ),
                .is_registration_inlier = inlier_ids.contains(tr.id)
            });
        }
    }

    const bool opt_lms_sorted = std::ranges::is_sorted(
        slam_res.optimized_landmarks,
        {},
        &mapping::OptimizedLandmarkEstimate::id
    );
    slam_ui.landmarks.reserve(landmarks.size());
    for (const mapping::GlobalLandmark& lm : landmarks) {
        utils::Position2d lm_pos = lm.position;
        utils::Covariance2d lm_marginal_cov = lm.marginal_covariance;
        if (!slam_res.optimized_landmarks.empty()) {
            const mapping::OptimizedLandmarkEstimate* matched_opt = nullptr;
            if (opt_lms_sorted) {
                const auto it = std::ranges::lower_bound(
                    slam_res.optimized_landmarks,
                    lm.id,
                    {},
                    &mapping::OptimizedLandmarkEstimate::id
                );
                if (it != slam_res.optimized_landmarks.end() && it->id == lm.id) {
                    matched_opt = &(*it);
                }
            } else {
                const auto it = std::ranges::find_if(
                    slam_res.optimized_landmarks,
                    [&](const mapping::OptimizedLandmarkEstimate& est) { return est.id == lm.id; }
                );
                if (it != slam_res.optimized_landmarks.end()) {
                    matched_opt = &(*it);
                }
            }
            if (matched_opt != nullptr) {
                lm_pos = matched_opt->position;
                lm_marginal_cov = matched_opt->marginal_covariance;
            }
        }
        slam_ui.landmarks.push_back(ui::UiLandmark{
            .id = lm.id,
            .status = to_ui_landmark_status(lm.status),
            .color = lm.color,
            .position = lm_pos,
            .marginal_covariance = lm_marginal_cov,
            .latest_observation_covariance = lm.latest_observation_covariance,
            .last_observed_frame = lm.last_observed_frame,
            .observation_count = lm.observation_count
        });
    }

    slam_ui.closure_candidates.reserve(lc.candidates.size());
    for (const loop_closure::LoopClosureCandidate& cand : lc.candidates) {
        slam_ui.closure_candidates.push_back(ui::UiClosureCandidate{
            .candidate_pose = cand.candidate_pose,
            .accepted = cand.accepted,
            .ambiguous_pattern =
                (cand.status == loop_closure::LoopClosureStatus::RejectedAmbiguousPattern)
        });
    }
    if (lc.accepted_candidate.has_value()) {
        slam_ui.accepted_closure_pose = lc.accepted_candidate->candidate_pose;
    }
    slam_ui.active_correspondences.reserve(lc.active_correspondences.size());
    for (const loop_closure::VerifiedLandmarkCorrespondence& corr : lc.active_correspondences) {
        slam_ui.active_correspondences.push_back(ui::UiClosureCorrespondence{
            .world_landmark_position = corr.world_landmark_position,
            .projected_world_position = corr.projected_world_position
        });
    }

    slam_ui.closure_correction = cached_closure
        ? std::move(cached_closure)
        : convert_closure_correction(slam_res.closure_correction.get());

    slam_ui.track = convert_track(track_reconstruction);

    ui::UiTelemetrySummary& tel = slam_ui.telemetry;
    tel.estimator_state = to_ui_estimator_state(odom_in.estimator_state);
    tel.estimator_state_label = odometry::estimator_state_to_label(odom_in.estimator_state);
    tel.registration_status_label =
        odometry::registration_status_to_label(odom_in.latest_registration.status);
    tel.loop_closure_status_label = loop_closure::loop_closure_status_to_label(lc.status);
    tel.track_status_label =
        planning::track_reconstruction_status_to_label(track_reconstruction.diagnostics.status);
    tel.slam_status_label = slam::optimization_status_to_label(slam_res.diagnostics.status);
    tel.slam_cone_factors = slam_res.diagnostics.cone_factors;
    tel.slam_relative_pose_factors = slam_res.diagnostics.relative_pose_factors;
    tel.slam_initial_cost = slam_res.diagnostics.initial_cost;
    tel.slam_final_cost = slam_res.diagnostics.final_cost;

    tel.scale_is_approx =
        (odom_in.scale_observability == odometry::ScaleObservability::Approximate);
    tel.scale_is_unavailable =
        (odom_in.scale_observability == odometry::ScaleObservability::Unavailable);
    tel.smoothed_speed = smoothed_speed;
    tel.speed_sigma = odom_in.speed_sigma;
    tel.smoothed_yaw_rate = smoothed_yaw_rate;
    tel.yaw_rate_sigma = odom_in.yaw_rate_sigma;

    tel.inlier_count = odom_in.latest_registration.inlier_count;
    tel.candidate_count = odom_in.latest_registration.candidate_count;
    tel.rms_residual = odom_in.latest_registration.rms_residual;

    tel.confirmed_landmarks = map_res.diagnostics.confirmed_landmarks;
    tel.tentative_landmarks = map_res.diagnostics.tentative_landmarks;
    tel.rejected_landmarks = map_res.diagnostics.rejected_landmarks;

    tel.active_inter_pass_matches = lc.diagnostics.active_inter_pass_matches;
    tel.total_closures_verified = lc.diagnostics.total_closures_verified;
    tel.lap_completed = lc.diagnostics.lap_completed;
    tel.completed_lap_count = lc.diagnostics.completed_lap_count;
    tel.total_distance = lc.diagnostics.total_distance;
    tel.current_lap_distance = lc.diagnostics.current_lap_distance;

    const planning::TrackReconstructionDiagnostics& pdiag = track_reconstruction.diagnostics;
    tel.left_boundary_cones_count = pdiag.left_boundary_cones_count;
    tel.right_boundary_cones_count = pdiag.right_boundary_cones_count;
    tel.boundary_outliers_rejected = pdiag.boundary_outliers_rejected;
    tel.spline_arc_length = pdiag.spline_arc_length;
    tel.estimated_nominal_width = pdiag.estimated_nominal_width;
    tel.left_boundary_rms_residual = pdiag.left_boundary_rms_residual;
    tel.right_boundary_rms_residual = pdiag.right_boundary_rms_residual;
    tel.max_abs_curvature = pdiag.max_abs_curvature;

    return slam_ui;
}

void UiSnapshotBuilder::reset() noexcept {
    this->cached_closure_source_ = nullptr;
    this->cached_closure_ui_ = ui::empty_ui_closure_correction();
}

std::pair<std::shared_ptr<const ui::VisionFrameData>,
          std::shared_ptr<const ui::SlamFrameData>>
UiSnapshotBuilder::build(
    const cv::Mat& original_bgr,
    cv::Mat detections_bgr,
    utils::SteadyTimePoint frame_captured_at,
    double overlay_ms,
    const PipelineStepResult& step_res,
    const VslamPipeline& pipeline,
    uint32_t max_coasting_frames
) {
    const utils::SteadyTimePoint build_start = std::chrono::steady_clock::now();
    const uint64_t frame_index = step_res.frame_index.value;

    auto vision = std::make_shared<ui::VisionFrameData>();
    vision->frame_index = frame_index;
    vision->original_bgr = original_bgr.clone();
    vision->detections_bgr = std::move(detections_bgr);

    vision->tracks.reserve(step_res.tracking.tracks.size());
    for (const tracking::ConeTrack& tr : step_res.tracking.tracks) {
        vision->tracks.push_back(ui::UiTrack{
            .id = tr.id,
            .state = to_ui_track_state(tr.state),
            .color = tr.color,
            .position = tr.position,
            .current_display_position = tr.current_observation_or_state_position(),
            .position_covariance = tr.position_covariance(),
            .current_display_covariance = tr.current_observation_or_state_covariance(),
            .prev_matched_position = tr.prev_matched_position,
            .missed_frames = tr.missed_frames
        });
    }

    for (const tracking::ObservationAssociation& assoc :
         step_res.tracking.observation_associations) {
        if (assoc.status == tracking::AssociationStatus::AmbiguousRejected) {
            vision->ambiguous_observations.push_back(ui::UiAmbiguousObservation{
                .position = assoc.observation.position
            });
        }
    }

    const tracking::TrackingDiagnostics& tdiag = step_res.tracking.diagnostics;
    vision->confirmed_tracks = tdiag.confirmed_tracks;
    vision->tentative_tracks = tdiag.tentative_tracks;
    vision->coasting_count = tdiag.coasting_count;
    vision->matched_count = tdiag.matched_count;
    vision->ambiguous_count = tdiag.ambiguous_count;

    const estimator::LoopClosureCorrectionSnapshot* corr_src =
        step_res.slam.closure_correction.get();
    if (corr_src == nullptr || !corr_src->has_correction) {
        this->cached_closure_source_ = nullptr;
        this->cached_closure_ui_ = ui::empty_ui_closure_correction();
    } else if (corr_src != this->cached_closure_source_) {
        this->cached_closure_source_ = corr_src;
        this->cached_closure_ui_ = convert_closure_correction(corr_src);
    }

    ui::UiLatencySnapshot ui_latency =
        convert_latency_summary(pipeline.latency_summary(), overlay_ms);

    auto slam_ui = std::make_shared<ui::SlamFrameData>(build_slam_frame_data(
        frame_index,
        step_res.predicted_odometry,
        step_res.tracking.tracks,
        pipeline.landmarks(),
        step_res.map,
        step_res.loop_closure,
        step_res.slam,
        pipeline.raw_trajectory(),
        step_res.track_reconstruction,
        max_coasting_frames,
        this->cached_closure_ui_,
        ui_latency
    ));

    const utils::SteadyTimePoint published_at = std::chrono::steady_clock::now();
    const double snapshot_build_ms = utils::elapsed_ms(build_start, published_at);
    slam_ui->latency.overlay_and_snapshot_ms = std::max(0.0, overlay_ms) + snapshot_build_ms;
    vision->frame_captured_at = frame_captured_at;
    vision->published_at = published_at;
    vision->worker_end_to_end_ms = utils::elapsed_ms(frame_captured_at, published_at);
    vision->has_capture_timestamp = true;

    return {std::move(vision), std::move(slam_ui)};
}

} // namespace pipeline

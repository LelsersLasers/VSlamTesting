#include "loop_closure/loop_closer.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "loop_closure/constellation_matcher.hpp"
#include "loop_closure/track_lock_aligner.hpp"

namespace loop_closure {

namespace {

// Computes drift- and kinematics-aware SE(2) correction bounds for Phase-1 local constellation
// search without mutating LoopClosureConfig.
[[nodiscard]] PoseCorrectionBounds compute_phase1_correction_bounds(
    bool in_closed_loop,
    bool phase2_yaw_observable,
    const LapTracker& lap_tracker,
    const LoopClosureConfig& config
) noexcept {
    PoseCorrectionBounds bounds{
        .max_translation = config.max_pose_translation_correction,
        .max_yaw = config.max_pose_yaw_correction
    };

    if (!in_closed_loop) {
        const double total_arc_m = lap_tracker.total_arc_length_m();
        const double drift_scaled_trans_m = std::min(
            config.max_drift_search_radius_fraction *
                utils::siValue(config.candidate_search_radius),
            config.open_loop_trans_drift_per_m * total_arc_m
        );
        bounds.max_translation = std::max(
            config.max_pose_translation_correction,
            utils::length(drift_scaled_trans_m)
        );
        const double drift_scaled_yaw_deg = std::min(
            utils::degValue(config.max_verification_heading_diff),
            config.open_loop_yaw_drift_deg_per_m * total_arc_m
        );
        bounds.max_yaw = std::max(
            config.max_pose_yaw_correction,
            utils::Angle{utils::degAngle(drift_scaled_yaw_deg)}
        );
        return bounds;
    }

    if (!phase2_yaw_observable) {
        bounds.max_yaw = std::max(
            config.max_pose_yaw_correction,
            config.max_verification_heading_diff
        );
    }
    if (lap_tracker.has_full_se2_lock_history()) {
        const double ds_since_lock_m = lap_tracker.arc_length_since_full_se2_lock_m();
        const double base_local_tol_m =
            config.closed_loop_base_trans_inlier_scale *
            utils::siValue(config.verification_inlier_radius);
        const double kinematic_drift_bound_m =
            base_local_tol_m +
            std::sin(utils::siValue(config.max_verification_heading_diff)) * ds_since_lock_m;
        bounds.max_translation = utils::length(std::clamp(
            kinematic_drift_bound_m,
            base_local_tol_m,
            utils::siValue(config.max_pose_translation_correction)
        ));
    }
    return bounds;
}

} // namespace

const char* loop_closure_status_to_label(LoopClosureStatus status) noexcept {
    switch (status) {
        case LoopClosureStatus::Inactive:
            return "OPEN_LOOP";
        case LoopClosureStatus::TrackingClosedLoop:
            return "CLOSED_LOOP_TRACKING";
        case LoopClosureStatus::Verified:
            return "CLOSURE_VERIFIED";
        case LoopClosureStatus::RejectedInsufficientInliers:
            return "REJ_INSUFFICIENT_INLIERS";
        case LoopClosureStatus::RejectedDegenerateArrangement:
            return "REJ_DEGENERATE_ARRANGEMENT";
        case LoopClosureStatus::RejectedHighResidual:
            return "REJ_HIGH_RESIDUAL";
        case LoopClosureStatus::RejectedAmbiguousPattern:
            return "REJ_AMBIGUOUS_PATTERN";
        case LoopClosureStatus::Relocalizing:
            return "RELOCALIZING";
    }
    return "OPEN_LOOP";
}

bool has_observable_inter_pass_se2_lock(
    const LoopClosureResult& loop_closure,
    const geometry::Pose2d& world_from_vehicle,
    size_t min_correspondences,
    double min_spread_sq_m2,
    utils::Length max_rms_residual
) noexcept {
    if (!loop_closure.allow_inter_pass_reobservation || !loop_closure.is_verified()) {
        return false;
    }
    const auto& corrs = loop_closure.active_correspondences;
    const size_t effective_required = std::max<size_t>(2, min_correspondences);
    if (corrs.size() < effective_required) {
        return false;
    }

    Eigen::Vector2d mean_loc = Eigen::Vector2d::Zero();
    for (const VerifiedLandmarkCorrespondence& c : corrs) {
        mean_loc += utils::siValue(c.local_position);
    }
    mean_loc /= static_cast<double>(corrs.size());

    double spread_sq_m2 = 0.0;
    double sum_sq_res_m2 = 0.0;
    for (const VerifiedLandmarkCorrespondence& c : corrs) {
        spread_sq_m2 += (utils::siValue(c.local_position) - mean_loc).squaredNorm();
        const utils::Position2d proj_world =
            world_from_vehicle.transform_point(c.local_position);
        const double res_m =
            utils::siValue(utils::distance(proj_world, c.world_landmark_position));
        sum_sq_res_m2 += res_m * res_m;
    }
    if (!std::isfinite(spread_sq_m2) || spread_sq_m2 < std::max(0.0, min_spread_sq_m2)) {
        return false;
    }
    const double rms_res_m = std::sqrt(sum_sq_res_m2 / static_cast<double>(corrs.size()));
    return std::isfinite(rms_res_m) && rms_res_m <= utils::siValue(max_rms_residual);
}

MapLoopClosureStepResult step_map_with_loop_closure(
    mapping::GlobalConeMap& global_map,
    LoopCloser& loop_closer,
    const std::vector<tracking::ConeTrack>& tracks,
    const odometry::OdometryResult& predicted_odometry
) {
    const mapping::GlobalMapConfig& map_cfg = global_map.config();
    const LoopClosureConfig& lc_cfg = loop_closer.config();
    const bool pose_valid = global_map.is_pose_valid_for_mapping(predicted_odometry);
    const bool should_evaluate_loop_closer =
        pose_valid ||
        predicted_odometry.estimator_state == odometry::EstimatorState::Lost ||
        loop_closer.is_relocalizing();

    LoopClosureResult loop_res = should_evaluate_loop_closer
        ? loop_closer.evaluate(tracks, predicted_odometry, global_map.landmarks())
        : LoopClosureResult{
              .aligned_odometry = predicted_odometry,
              .allow_inter_pass_reobservation = true
          };

    std::vector<std::pair<utils::TrackId, utils::LandmarkId>> verified_pairs;
    if (loop_res.status == LoopClosureStatus::Verified ||
        loop_res.relocalized_from_tracking_loss) {
        verified_pairs.reserve(loop_res.active_correspondences.size());
        for (const VerifiedLandmarkCorrespondence& corr : loop_res.active_correspondences) {
            if (corr.track_id.is_valid() && corr.landmark_id.is_valid()) {
                verified_pairs.emplace_back(corr.track_id, corr.landmark_id);
            }
        }
    }

    const bool allow_post_lap_new_landmarks =
        !loop_res.diagnostics.lap_completed ||
        has_observable_inter_pass_se2_lock(
            loop_res,
            loop_res.aligned_odometry.current_pose,
            map_cfg.post_lap_new_landmark_min_matches,
            lc_cfg.min_track_lock_kabsch_spread_m2,
            lc_cfg.max_verified_rms_residual
        );

    mapping::GlobalMapAssociationStep step = global_map.associate_and_fuse(
        tracks,
        mapping::MapAlignmentContext{
            .aligned_odometry = loop_res.aligned_odometry,
            .allow_inter_pass_reobservation = loop_res.allow_inter_pass_reobservation,
            .in_mapped_corridor = loop_res.in_mapped_corridor,
            .lap_completed = loop_res.diagnostics.lap_completed,
            .allow_post_lap_new_landmarks = allow_post_lap_new_landmarks,
            .verified_track_to_landmark = std::move(verified_pairs)
        }
    );

    bool cross_lap_se2_lock_verified = false;
    if (step.pose_valid_for_mapping) {
        loop_closer.update_post_association(
            step.current_frame,
            step.aligned_odometry.current_pose,
            global_map.landmarks(),
            step.associations,
            loop_res
        );
        cross_lap_se2_lock_verified =
            (loop_res.diagnostics.active_inter_pass_matches >=
             map_cfg.existence.min_inter_pass_matches_for_pruning) &&
            has_observable_inter_pass_se2_lock(
                loop_res,
                step.aligned_odometry.current_pose,
                map_cfg.existence.min_inter_pass_matches_for_pruning,
                lc_cfg.min_track_lock_kabsch_spread_m2,
                map_cfg.existence.max_pruning_closure_rms_residual
            );
    }

    mapping::GlobalMapResult map_res = global_map.finalize_frame(
        std::move(step),
        cross_lap_se2_lock_verified
    );
    return MapLoopClosureStepResult{
        .map = std::move(map_res),
        .loop_closure = std::move(loop_res)
    };
}

LoopCloser::LoopCloser(const LoopClosureConfig& config)
    : config_(config) {}

void LoopCloser::reset() noexcept {
    this->last_inter_pass_match_frame_.reset();
    this->global_relocalizer_.reset();
    this->lap_tracker_.reset();
    this->post_lap_tracking_lost_ = false;
    this->last_valid_scale_observability_ = odometry::ScaleObservability::Approximate;
    this->total_candidates_evaluated_ = 0;
    this->total_closures_verified_ = 0;
    this->total_ambiguous_rejected_ = 0;
    this->total_relocalizations_verified_ = 0;
}

LoopClosureResult LoopCloser::evaluate(
    std::span<const tracking::ConeTrack> tracks,
    const odometry::OdometryResult& predicted_odometry,
    std::span<const mapping::GlobalLandmark> landmarks
) {
    const uint64_t current_frame = predicted_odometry.frame_index.value;

    auto stamp_cumulative_diagnostics = [&](LoopClosureResult& out_res) {
        out_res.diagnostics.total_candidates_evaluated = this->total_candidates_evaluated_;
        out_res.diagnostics.total_closures_verified = this->total_closures_verified_;
        out_res.diagnostics.total_ambiguous_rejected = this->total_ambiguous_rejected_;
        out_res.diagnostics.total_relocalizations_verified =
            this->total_relocalizations_verified_;
    };

    // Post-lap temporary tracking-loss recovery: once a full lap map exists and odometry enters
    // EstimatorState::Lost, hold mapping safely gated (Lost / RELOCALIZING) and run pose-prior-free
    // GlobalRelocalizer using local VO step deltas until multi-frame verification succeeds.
    if (this->lap_tracker_.has_completed_lap() &&
        predicted_odometry.estimator_state == odometry::EstimatorState::Lost) {
        this->post_lap_tracking_lost_ = true;
    }

    if (this->post_lap_tracking_lost_) {
        LoopClosureResult recovery_result;
        recovery_result.status = LoopClosureStatus::Relocalizing;
        recovery_result.is_relocalizing = true;
        recovery_result.allow_inter_pass_reobservation = false;
        recovery_result.aligned_odometry = predicted_odometry;
        recovery_result.aligned_odometry.estimator_state = odometry::EstimatorState::Lost;
        recovery_result.aligned_odometry.pose_observable = false;
        recovery_result.aligned_odometry.scale_observability =
            odometry::ScaleObservability::Unavailable;
        recovery_result.aligned_odometry.smoothed_speed = std::nullopt;
        recovery_result.aligned_odometry.smoothed_yaw_rate = std::nullopt;
        if (recovery_result.aligned_odometry.latest_node.has_value()) {
            recovery_result.aligned_odometry.latest_node->estimator_state =
                odometry::EstimatorState::Lost;
            recovery_result.aligned_odometry.latest_node->pose_observable = false;
            recovery_result.aligned_odometry.latest_node->odometry_chain_broken = true;
        }
        recovery_result.diagnostics.frame_index = predicted_odometry.frame_index;
        recovery_result.diagnostics.status = LoopClosureStatus::Relocalizing;
        recovery_result.diagnostics.lap_completed = true;
        recovery_result.diagnostics.completed_lap_count = this->lap_tracker_.completed_lap_count();
        recovery_result.diagnostics.first_lap_completion_frame =
            this->lap_tracker_.first_lap_completion_frame();

        const std::vector<QueryCone> query_cones =
            collect_query_cones(tracks, this->config_);
        recovery_result.diagnostics.query_cones_count = query_cones.size();
        const std::optional<geometry::Pose2d> local_step_delta =
            predicted_odometry.latest_registration.is_accepted()
                ? std::optional<geometry::Pose2d>(
                      predicted_odometry.latest_registration.relative_pose
                  )
                : std::nullopt;

        this->global_relocalizer_.evaluate(
            query_cones,
            landmarks,
            current_frame,
            predicted_odometry.current_pose,
            this->config_,
            recovery_result,
            this->total_candidates_evaluated_,
            this->total_closures_verified_,
            this->total_ambiguous_rejected_,
            true,
            local_step_delta,
            uint64_t{0}
        );

        if (recovery_result.status == LoopClosureStatus::Verified &&
            recovery_result.accepted_candidate.has_value()) {
            const geometry::Pose2d& reloc_pose =
                recovery_result.accepted_candidate->candidate_pose;
            const geometry::WorldPoseCovariance3d reloc_cov =
                estimate_se2_pose_covariance_from_correspondences(
                    reloc_pose,
                    recovery_result.active_correspondences,
                    query_cones,
                    landmarks,
                    this->config_
                );

            this->post_lap_tracking_lost_ = false;
            ++this->total_relocalizations_verified_;
            recovery_result.is_relocalizing = false;
            recovery_result.relocalized_from_tracking_loss = true;
            recovery_result.aligned_odometry = predicted_odometry;
            recovery_result.aligned_odometry.current_pose = reloc_pose;
            recovery_result.aligned_odometry.current_pose_covariance = reloc_cov;
            recovery_result.aligned_odometry.estimator_state = odometry::EstimatorState::Tracking;
            recovery_result.aligned_odometry.pose_observable = true;
            recovery_result.aligned_odometry.scale_observability =
                this->last_valid_scale_observability_;
            if (!predicted_odometry.latest_registration.is_accepted()) {
                recovery_result.aligned_odometry.smoothed_speed = std::nullopt;
                recovery_result.aligned_odometry.smoothed_yaw_rate = std::nullopt;
            }
            if (recovery_result.aligned_odometry.latest_node.has_value()) {
                recovery_result.aligned_odometry.latest_node->world_from_vehicle = reloc_pose;
                recovery_result.aligned_odometry.latest_node->pose_covariance = reloc_cov;
                recovery_result.aligned_odometry.latest_node->estimator_state =
                    odometry::EstimatorState::Tracking;
                recovery_result.aligned_odometry.latest_node->pose_observable = true;
                recovery_result.aligned_odometry.latest_node->odometry_chain_broken = true;
            }
        }

        stamp_cumulative_diagnostics(recovery_result);
        return recovery_result;
    }

    if (predicted_odometry.estimator_state == odometry::EstimatorState::Lost) {
        // Pre-lap tracking loss before a full lap map exists: keep open-loop Lap-1 behavior
        // unchanged without blocking resumption on unmapped frontier cones.
        LoopClosureResult lost_result;
        lost_result.aligned_odometry = predicted_odometry;
        lost_result.allow_inter_pass_reobservation = true;
        lost_result.diagnostics.frame_index = predicted_odometry.frame_index;
        lost_result.diagnostics.lap_completed = this->lap_tracker_.has_completed_lap();
        lost_result.diagnostics.completed_lap_count = this->lap_tracker_.completed_lap_count();
        lost_result.diagnostics.first_lap_completion_frame =
            this->lap_tracker_.first_lap_completion_frame();
        stamp_cumulative_diagnostics(lost_result);
        return lost_result;
    }

    if (predicted_odometry.scale_observability != odometry::ScaleObservability::Unavailable) {
        this->last_valid_scale_observability_ = predicted_odometry.scale_observability;
    }

    const bool in_closed_loop =
        this->last_inter_pass_match_frame_.has_value() &&
        (current_frame >= *this->last_inter_pass_match_frame_) &&
        (current_frame <= *this->last_inter_pass_match_frame_ + this->config_.closed_loop_hold_frames);

    const Eigen::Vector2d pred_pos_m = utils::siValue(predicted_odometry.current_pose.translation);
    const double pred_yaw_rad = utils::siValue(predicted_odometry.current_pose.yaw);

    const std::vector<HistoricalLandmark> candidate_landmarks = collect_candidate_landmarks(
        landmarks,
        current_frame,
        pred_pos_m,
        pred_yaw_rad,
        this->config_
    );
    const bool in_mapped_corridor =
        in_closed_loop &&
        (candidate_landmarks.size() >= this->config_.corridor_min_historical_landmarks);

    LoopClosureResult result;
    result.aligned_odometry = predicted_odometry;
    result.allow_inter_pass_reobservation = in_closed_loop;
    result.in_mapped_corridor = in_mapped_corridor;
    result.diagnostics.frame_index = predicted_odometry.frame_index;
    result.diagnostics.candidate_landmarks_count = candidate_landmarks.size();
    result.diagnostics.lap_completed = this->lap_tracker_.has_completed_lap();
    result.diagnostics.completed_lap_count = this->lap_tracker_.completed_lap_count();
    result.diagnostics.first_lap_completion_frame =
        this->lap_tracker_.first_lap_completion_frame();

    const std::vector<QueryCone> query_cones = collect_query_cones(tracks, this->config_);
    result.diagnostics.query_cones_count = query_cones.size();

    // Phase 2: Attempt rigid SE(2) alignment from local tracks already owning earlier-pass landmarks.
    const bool sparse_map_or_queries =
        (candidate_landmarks.size() < this->config_.min_constellation_landmarks) ||
        (query_cones.size() < this->config_.min_verified_inliers);
    const bool allow_phase2_track_lock =
        in_closed_loop ||
        (candidate_landmarks.size() < this->config_.min_constellation_landmarks);

    TrackLockAlignmentOutcome phase2 = align_from_locked_tracks(
        tracks,
        landmarks,
        current_frame,
        predicted_odometry,
        in_closed_loop,
        allow_phase2_track_lock,
        result,
        this->config_
    );
    if (phase2.result.has_value()) {
        stamp_cumulative_diagnostics(*phase2.result);
        if (phase2.full_se2_healthy) {
            this->lap_tracker_.record_full_se2_lock();
        }
        if (phase2.full_se2_healthy || sparse_map_or_queries) {
            this->global_relocalizer_.reset();
            return std::move(*phase2.result);
        }
    }

    auto maybe_try_global_relocalization = [&]() {
        if (this->lap_tracker_.has_completed_lap() && !in_closed_loop) {
            this->global_relocalizer_.evaluate(
                query_cones,
                landmarks,
                current_frame,
                predicted_odometry.current_pose,
                this->config_,
                result,
                this->total_candidates_evaluated_,
                this->total_closures_verified_,
                this->total_ambiguous_rejected_
            );
        }
    };

    if (candidate_landmarks.size() < this->config_.min_constellation_landmarks) {
        result.status = in_closed_loop
            ? LoopClosureStatus::TrackingClosedLoop
            : LoopClosureStatus::Inactive;
        result.allow_inter_pass_reobservation =
            in_closed_loop || (landmarks.size() < this->config_.min_sparse_map_landmarks);
        result.diagnostics.status = result.status;
        maybe_try_global_relocalization();
        stamp_cumulative_diagnostics(result);
        return result;
    }

    if (query_cones.size() < this->config_.min_verified_inliers) {
        result.status = in_closed_loop
            ? LoopClosureStatus::TrackingClosedLoop
            : LoopClosureStatus::Inactive;
        result.allow_inter_pass_reobservation = in_closed_loop;
        result.diagnostics.status = result.status;
        stamp_cumulative_diagnostics(result);
        return result;
    }

    // Phase 1: Local constellation candidate generation, 1-to-1 geometric verification, and ambiguity rejection.
    const PoseCorrectionBounds phase1_bounds = compute_phase1_correction_bounds(
        in_closed_loop,
        phase2.yaw_observable,
        this->lap_tracker_,
        this->config_
    );
    const std::vector<RawPoseHypothesis> raw_hypotheses = generate_local_pair_hypotheses(
        query_cones,
        candidate_landmarks,
        pred_pos_m,
        pred_yaw_rad,
        phase1_bounds,
        this->config_
    );
    result.diagnostics.raw_pair_hypotheses_count = raw_hypotheses.size();

    std::vector<PoseCluster> clusters = cluster_raw_hypotheses(
        raw_hypotheses,
        this->config_.hypothesis_cluster_radius,
        this->config_.hypothesis_cluster_yaw
    );
    for (PoseCluster& cl : clusters) {
        score_pose_cluster(cl, query_cones, candidate_landmarks, this->config_);
    }
    sort_pose_clusters(clusters);
    result.diagnostics.distinct_candidates_count = clusters.size();
    this->total_candidates_evaluated_ += clusters.size();

    const size_t max_eval =
        std::min(clusters.size(), std::max<size_t>(2, this->config_.max_published_candidates));
    std::vector<LoopClosureCandidate> evaluated_candidates;
    evaluated_candidates.reserve(max_eval);
    for (size_t i = 0; i < max_eval; ++i) {
        evaluated_candidates.push_back(evaluate_and_refine_candidate(
            clusters[i],
            predicted_odometry.current_pose,
            query_cones,
            candidate_landmarks,
            phase1_bounds,
            this->config_,
            true
        ));
    }
    sort_refined_candidates(evaluated_candidates);

    const LoopClosureStatus verification_status = classify_candidates_and_reject_ambiguity(
        evaluated_candidates,
        query_cones.size(),
        VerificationThresholds::local_from(this->config_),
        this->config_
    );
    if (verification_status == LoopClosureStatus::RejectedAmbiguousPattern) {
        ++this->total_ambiguous_rejected_;
    }

    result.status = verification_status;
    result.diagnostics.status = verification_status;

    const bool phase1_consistent_with_locked_anchor =
        !phase2.anchor_valid ||
        (!evaluated_candidates.empty() &&
         utils::siValue(utils::distance(
             evaluated_candidates.front().candidate_pose.transform_point(
                 utils::pos2d(phase2.mean_local_m)
             ),
             utils::pos2d(phase2.mean_world_m)
         )) <= this->config_.track_lock_anchor_consistency_inlier_scale *
                   utils::siValue(this->config_.verification_inlier_radius));

    if (verification_status == LoopClosureStatus::Verified &&
        !evaluated_candidates.empty() &&
        phase1_consistent_with_locked_anchor) {
        this->global_relocalizer_.reset();
        this->lap_tracker_.record_full_se2_lock();
        populate_accepted_closure_result(result, evaluated_candidates.front(), current_frame);
        const bool recovering_from_lock_dropout =
            !in_closed_loop ||
            (phase2.active_lock_count == 0 &&
             this->last_inter_pass_match_frame_.has_value() &&
             (*this->last_inter_pass_match_frame_ + 1 < current_frame));
        if (!recovering_from_lock_dropout) {
            result.status = LoopClosureStatus::TrackingClosedLoop;
            result.diagnostics.status = LoopClosureStatus::TrackingClosedLoop;
            result.closure_triggered_this_frame = false;
        } else {
            ++this->total_closures_verified_;
        }
        result.candidates = std::move(evaluated_candidates);
    } else if (phase2.result.has_value()) {
        this->global_relocalizer_.reset();
        phase2.result->candidates = std::move(evaluated_candidates);
        phase2.result->diagnostics.raw_pair_hypotheses_count =
            result.diagnostics.raw_pair_hypotheses_count;
        phase2.result->diagnostics.distinct_candidates_count =
            result.diagnostics.distinct_candidates_count;
        stamp_cumulative_diagnostics(*phase2.result);
        return std::move(*phase2.result);
    } else {
        if (in_closed_loop) {
            result.allow_inter_pass_reobservation = true;
        }
        result.candidates = std::move(evaluated_candidates);
        maybe_try_global_relocalization();
    }

    stamp_cumulative_diagnostics(result);
    return result;
}

void LoopCloser::update_post_association(
    uint64_t current_frame,
    const geometry::Pose2d& current_pose,
    std::span<const mapping::GlobalLandmark> landmarks,
    std::span<const mapping::FrameLandmarkAssociation> associations,
    LoopClosureResult& result
) {
    const bool has_inter_pass_activity = this->lap_tracker_.update_post_association(
        current_frame,
        current_pose,
        landmarks,
        associations,
        this->config_,
        result
    );
    if (has_inter_pass_activity) {
        this->last_inter_pass_match_frame_ = current_frame;
    }
}

} // namespace loop_closure

#include "loop_closure/tracking_loss_relocalizer.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace loop_closure {

namespace {

// Counts active Confirmed landmarks with non-empty observation history.
[[nodiscard]] size_t count_confirmed_landmarks(
    std::span<const mapping::GlobalLandmark> landmarks
) noexcept {
    size_t count = 0;
    for (const mapping::GlobalLandmark& lm : landmarks) {
        if (lm.status == mapping::LandmarkStatus::Confirmed && !lm.observation_history.empty()) {
            ++count;
        }
    }
    return count;
}

// Returns true if any verified correspondence links to an earlier-pass landmark.
[[nodiscard]] bool has_earlier_pass_correspondence(
    std::span<const VerifiedLandmarkCorrespondence> correspondences,
    uint64_t current_frame,
    uint64_t reobservation_min_frame_gap
) noexcept {
    for (const VerifiedLandmarkCorrespondence& c : correspondences) {
        if (current_frame >= c.landmark_created_frame + reobservation_min_frame_gap) {
            return true;
        }
    }
    return false;
}

// Marks `result` as actively relocalizing and gates odometry observability so mapping skips safely.
void mark_result_relocalizing(LoopClosureResult& result) noexcept {
    result.status = LoopClosureStatus::Relocalizing;
    result.diagnostics.status = LoopClosureStatus::Relocalizing;
    result.is_relocalizing = true;
    result.relocalized_from_tracking_loss = false;
    result.allow_inter_pass_reobservation = false;
    result.allow_tracking_loss_reassociation = false;
    result.in_mapped_corridor = false;
    result.closure_triggered_this_frame = false;

    result.aligned_odometry.estimator_state = odometry::EstimatorState::Lost;
    result.aligned_odometry.pose_observable = false;
    result.aligned_odometry.scale_observability = odometry::ScaleObservability::Unavailable;
    result.aligned_odometry.smoothed_speed = std::nullopt;
    result.aligned_odometry.smoothed_yaw_rate = std::nullopt;
    if (result.aligned_odometry.latest_node.has_value()) {
        result.aligned_odometry.latest_node->estimator_state = odometry::EstimatorState::Lost;
        result.aligned_odometry.latest_node->pose_observable = false;
        result.aligned_odometry.latest_node->odometry_chain_broken = true;
    }
}

} // namespace

void TrackingLossRelocalizer::reset() noexcept {
    this->active_ = false;
    this->has_last_known_pose_ = false;
    this->last_known_pose_ = geometry::Pose2d::identity();
    this->last_known_timestamp_ = utils::duration(0.0);
    this->last_known_frame_ = 0;
    this->last_valid_scale_observability_ = odometry::ScaleObservability::Approximate;
    this->pending_.reset();
    this->last_recovered_frame_.reset();
    this->total_recoveries_verified_ = 0;
}

void TrackingLossRelocalizer::record_valid_pose(const odometry::OdometryResult& odometry) noexcept {
    if (odometry.estimator_state == odometry::EstimatorState::Lost) {
        return;
    }
    this->has_last_known_pose_ = true;
    this->last_known_pose_ = odometry.current_pose;
    this->last_known_timestamp_ = odometry.timestamp;
    this->last_known_frame_ = odometry.frame_index.value;
    if (odometry.scale_observability != odometry::ScaleObservability::Unavailable) {
        this->last_valid_scale_observability_ = odometry.scale_observability;
    }
}

bool TrackingLossRelocalizer::maybe_activate_on_loss(
    const odometry::OdometryResult& odometry,
    std::span<const mapping::GlobalLandmark> landmarks,
    const LoopClosureConfig& config
) noexcept {
    if (this->active_) {
        return true;
    }
    if (odometry.estimator_state != odometry::EstimatorState::Lost) {
        return false;
    }
    if (count_confirmed_landmarks(landmarks) < config.min_constellation_landmarks) {
        return false;
    }
    this->active_ = true;
    this->pending_.reset();
    return true;
}

bool TrackingLossRelocalizer::in_reassociation_grace_window(
    uint64_t current_frame,
    const LoopClosureConfig& config
) const noexcept {
    return this->last_recovered_frame_.has_value() &&
           (current_frame >= *this->last_recovered_frame_) &&
           (current_frame <=
            *this->last_recovered_frame_ + config.recovery_reassociation_grace_frames);
}

void TrackingLossRelocalizer::finalize_confirmed_recovery(
    const LoopClosureCandidate& verified,
    std::span<const QueryCone> query_cones,
    std::span<const mapping::GlobalLandmark> landmarks,
    const odometry::OdometryResult& predicted_odometry,
    const LoopClosureConfig& config,
    LoopClosureResult& result,
    size_t& total_closures_verified
) {
    const uint64_t current_frame = predicted_odometry.frame_index.value;
    const geometry::WorldPoseCovariance3d reloc_cov =
        estimate_se2_pose_covariance_from_correspondences(
            verified.candidate_pose,
            verified.correspondences,
            query_cones,
            landmarks,
            config
        );

    this->active_ = false;
    this->pending_.reset();
    this->last_recovered_frame_ = current_frame;
    ++this->total_recoveries_verified_;

    // Populate aligned_odometry with the verified SE(2) world pose and restored observability.
    result.aligned_odometry = predicted_odometry;
    result.aligned_odometry.current_pose = verified.candidate_pose;
    result.aligned_odometry.current_pose_covariance = reloc_cov;
    result.aligned_odometry.estimator_state = odometry::EstimatorState::Tracking;
    result.aligned_odometry.pose_observable = true;
    result.aligned_odometry.scale_observability = this->last_valid_scale_observability_;
    if (!predicted_odometry.latest_registration.is_accepted()) {
        result.aligned_odometry.smoothed_speed = std::nullopt;
        result.aligned_odometry.smoothed_yaw_rate = std::nullopt;
    }
    if (result.aligned_odometry.latest_node.has_value()) {
        result.aligned_odometry.latest_node->world_from_vehicle = verified.candidate_pose;
        result.aligned_odometry.latest_node->pose_covariance = reloc_cov;
        result.aligned_odometry.latest_node->estimator_state = odometry::EstimatorState::Tracking;
        result.aligned_odometry.latest_node->pose_observable = true;
        result.aligned_odometry.latest_node->odometry_chain_broken = true;
    }

    populate_accepted_closure_result(result, verified, current_frame);
    result.is_relocalizing = false;
    result.relocalized_from_tracking_loss = true;
    result.allow_tracking_loss_reassociation = true;
    result.candidates = {verified};

    const bool matched_earlier_pass = has_earlier_pass_correspondence(
        verified.correspondences,
        current_frame,
        config.reobservation_min_frame_gap
    );
    if (matched_earlier_pass) {
        ++total_closures_verified;
    } else {
        // Same-pass recovery against recently mapped cones: keep open-loop tracking semantics
        // without falsely entering closed-loop mode or recording a loop-closure event.
        result.status = LoopClosureStatus::Relocalized;
        result.diagnostics.status = LoopClosureStatus::Relocalized;
        result.closure_triggered_this_frame = false;
        result.allow_inter_pass_reobservation = false;
        result.in_mapped_corridor = false;
    }

    result.diagnostics.total_relocalizations_verified = this->total_recoveries_verified_;
    this->record_valid_pose(result.aligned_odometry);
}

void TrackingLossRelocalizer::evaluate(
    std::span<const tracking::ConeTrack> tracks,
    const odometry::OdometryResult& predicted_odometry,
    std::span<const mapping::GlobalLandmark> landmarks,
    const LoopClosureConfig& config,
    LoopClosureResult& result,
    size_t& total_candidates_evaluated,
    size_t& total_closures_verified,
    size_t& total_ambiguous_rejected
) {
    const uint64_t current_frame = predicted_odometry.frame_index.value;
    mark_result_relocalizing(result);
    result.diagnostics.total_relocalizations_verified = this->total_recoveries_verified_;

    const std::vector<QueryCone> query_cones = collect_query_cones(
        tracks,
        config,
        config.recovery_min_query_track_hits
    );
    result.diagnostics.query_cones_count = query_cones.size();
    if (query_cones.size() < config.min_verified_inliers) {
        if (this->pending_.has_value()) {
            ++this->pending_->consecutive_misses;
            if (this->pending_->consecutive_misses > config.global_reloc_max_consecutive_misses) {
                this->pending_.reset();
            }
        }
        return;
    }

    const std::optional<geometry::Pose2d> local_step_delta =
        predicted_odometry.latest_registration.is_accepted()
            ? std::optional<geometry::Pose2d>(predicted_odometry.latest_registration.relative_pose)
            : std::nullopt;
    const size_t min_global_inliers =
        std::max(config.min_verified_inliers, config.global_reloc_min_inliers);

    // Step 1: Propagate and verify any active pending recovery hypothesis.
    if (this->pending_.has_value()) {
        PendingRecoveryHypothesis& pending = *this->pending_;
        const bool frame_gap_ok =
            (current_frame > pending.last_verified_frame) &&
            (current_frame <=
             pending.last_verified_frame + config.global_reloc_temporal_max_frame_gap);
        if (!frame_gap_ok) {
            this->pending_.reset();
        } else {
            const geometry::Pose2d expected_pose = local_step_delta.has_value()
                ? pending.last_candidate_pose.compose(*local_step_delta)
                : pending.last_candidate_pose;
            const ConstellationSearchPolicy policy = pending.is_local_seed
                ? ConstellationSearchPolicy::tracking_recovery_local(config)
                : ConstellationSearchPolicy::tracking_recovery_global(config);
            const double tol_scale = local_step_delta.has_value() ? 1.0 : 1.5;
            const utils::Length trans_tol = tol_scale * config.recovery_temporal_trans_tol;
            const utils::Angle yaw_tol = tol_scale * config.recovery_temporal_yaw_tol;

            if (std::optional<LoopClosureCandidate> verified = verify_propagated_pose_candidate(
                    expected_pose,
                    predicted_odometry.current_pose,
                    query_cones,
                    landmarks,
                    current_frame,
                    policy,
                    trans_tol,
                    yaw_tol,
                    config
                )) {
                const double step_m = local_step_delta.has_value()
                    ? utils::siValue(utils::norm(local_step_delta->translation))
                    : utils::siValue(utils::distance(
                          pending.last_candidate_pose.translation,
                          verified->candidate_pose.translation
                      ));
                if (std::isfinite(step_m) &&
                    step_m <= utils::siValue(config.max_valid_odometry_step)) {
                    pending.accumulated_travel_m += step_m;
                }
                pending.last_verified_frame = current_frame;
                pending.last_candidate_pose = verified->candidate_pose;
                ++pending.consistent_frames;
                pending.consecutive_misses = 0;
                record_unique_landmark_ids(
                    pending.confirmed_landmark_ids,
                    verified->correspondences
                );

                bool confirmed = false;
                if (pending.is_local_seed) {
                    const uint32_t req_frames =
                        std::max<uint32_t>(1, config.recovery_local_min_consistent_frames);
                    confirmed = (pending.consistent_frames >= req_frames);
                } else {
                    const bool has_enough_frames =
                        pending.consistent_frames >= config.global_reloc_min_consistent_frames;
                    const bool has_enough_travel =
                        pending.accumulated_travel_m >=
                        utils::siValue(config.global_reloc_min_confirmation_travel);
                    const bool has_enough_landmarks =
                        pending.confirmed_landmark_ids.size() >=
                            config.global_reloc_min_unique_landmarks ||
                        (pending.consistent_frames >=
                             config.global_reloc_min_consistent_frames + 1 &&
                         pending.confirmed_landmark_ids.size() >= min_global_inliers);
                    confirmed = has_enough_frames && has_enough_travel && has_enough_landmarks;
                }

                if (confirmed) {
                    this->finalize_confirmed_recovery(
                        *verified,
                        query_cones,
                        landmarks,
                        predicted_odometry,
                        config,
                        result,
                        total_closures_verified
                    );
                } else {
                    result.candidates = {*verified};
                }
                return;
            }

            ++pending.consecutive_misses;
            if (pending.consecutive_misses <= config.global_reloc_max_consecutive_misses) {
                return;
            }
            this->pending_.reset();
        }
    }

    // Step 2: Gather both local-envelope and full-map constellation candidates and classify them
    // jointly so a distant higher-inlier match or periodic alias anywhere in the map can never be
    // hidden from ambiguity rejection.
    std::vector<LoopClosureCandidate> merged_candidates;
    std::optional<PoseCorrectionBounds> local_bounds_opt{};

    auto merge_candidate = [&](LoopClosureCandidate&& cand) {
        const double dup_rad_m = utils::siValue(config.hypothesis_cluster_radius);
        const double dup_yaw_rad = utils::siValue(config.hypothesis_cluster_yaw);
        for (LoopClosureCandidate& existing : merged_candidates) {
            const double dt_m = utils::siValue(
                utils::distance(existing.candidate_pose.translation, cand.candidate_pose.translation)
            );
            const double dyaw_rad = std::abs(wrap_angle_rad(
                utils::siValue(existing.candidate_pose.yaw) - utils::siValue(cand.candidate_pose.yaw)
            ));
            if (dt_m <= dup_rad_m && dyaw_rad <= dup_yaw_rad) {
                if (cand.inlier_count > existing.inlier_count ||
                    (cand.inlier_count == existing.inlier_count &&
                     cand.total_cost < existing.total_cost)) {
                    existing = std::move(cand);
                }
                return;
            }
        }
        merged_candidates.push_back(std::move(cand));
    };

    const ConstellationSearchPolicy local_policy =
        ConstellationSearchPolicy::tracking_recovery_local(config);
    if (this->has_last_known_pose_) {
        const double dt_lost_s = std::max(
            0.0,
            utils::siValue(predicted_odometry.timestamp - this->last_known_timestamp_)
        );
        const double local_trans_m = std::clamp(
            utils::siValue(config.recovery_local_base_search_radius) +
                utils::siValue(config.recovery_max_assumed_speed) * dt_lost_s,
            utils::siValue(config.recovery_local_base_search_radius),
            utils::siValue(config.recovery_max_local_search_radius)
        );
        const double local_yaw_rad = std::clamp(
            utils::siValue(config.recovery_local_base_yaw_tolerance) +
                utils::siValue(config.recovery_max_assumed_yaw_rate) * dt_lost_s,
            utils::siValue(config.recovery_local_base_yaw_tolerance),
            utils::siValue(config.recovery_max_local_yaw_tolerance)
        );
        local_bounds_opt = PoseCorrectionBounds{
            .max_translation = utils::length(local_trans_m),
            .max_yaw = utils::angle(local_yaw_rad)
        };
        const utils::Length landmark_radius =
            local_bounds_opt->max_translation + config.max_query_cone_range;

        const std::vector<HistoricalLandmark> local_landmarks = collect_candidate_landmarks(
            landmarks,
            current_frame,
            utils::siValue(this->last_known_pose_.translation),
            utils::siValue(this->last_known_pose_.yaw),
            config,
            landmark_radius,
            local_policy
        );
        ConstellationSearchOutcome local_attempt = run_local_constellation_search(
            query_cones,
            local_landmarks,
            this->last_known_pose_,
            *local_bounds_opt,
            local_policy,
            config
        );

        result.diagnostics.candidate_landmarks_count =
            std::max(result.diagnostics.candidate_landmarks_count, local_attempt.map_landmarks_count);
        result.diagnostics.raw_pair_hypotheses_count += local_attempt.raw_hypotheses_count;
        result.diagnostics.distinct_candidates_count += local_attempt.clusters_count;
        total_candidates_evaluated += local_attempt.clusters_count;
        for (LoopClosureCandidate& cand : local_attempt.candidates) {
            merge_candidate(std::move(cand));
        }
    }

    const ConstellationSearchPolicy global_policy =
        ConstellationSearchPolicy::tracking_recovery_global(config);
    if (query_cones.size() >= min_global_inliers) {
        ConstellationSearchOutcome global_attempt = run_global_constellation_search(
            query_cones,
            landmarks,
            current_frame,
            predicted_odometry.current_pose,
            global_policy,
            config
        );
        result.diagnostics.candidate_landmarks_count =
            std::max(result.diagnostics.candidate_landmarks_count, global_attempt.map_landmarks_count);
        result.diagnostics.raw_pair_hypotheses_count += global_attempt.raw_hypotheses_count;
        result.diagnostics.distinct_candidates_count += global_attempt.clusters_count;
        total_candidates_evaluated += global_attempt.clusters_count;
        for (LoopClosureCandidate& cand : global_attempt.candidates) {
            merge_candidate(std::move(cand));
        }
    }

    if (merged_candidates.empty()) {
        return;
    }

    sort_refined_candidates(merged_candidates);

    const bool top_within_local_envelope =
        this->has_last_known_pose_ &&
        local_bounds_opt.has_value() &&
        utils::distance(
            merged_candidates.front().candidate_pose.translation,
            this->last_known_pose_.translation
        ) <= local_bounds_opt->max_translation &&
        utils::abs(geometry::wrap_angle(
            merged_candidates.front().candidate_pose.yaw - this->last_known_pose_.yaw
        )) <= local_bounds_opt->max_yaw;

    const VerificationThresholds& seed_thresholds = top_within_local_envelope
        ? local_policy.thresholds
        : global_policy.thresholds;
    const LoopClosureStatus joint_status = classify_candidates_and_reject_ambiguity(
        merged_candidates,
        query_cones.size(),
        seed_thresholds,
        config
    );
    if (joint_status == LoopClosureStatus::RejectedAmbiguousPattern) {
        ++total_ambiguous_rejected;
    }

    if (joint_status == LoopClosureStatus::Verified && !merged_candidates.empty()) {
        const LoopClosureCandidate& cand = merged_candidates.front();
        const bool is_local_seed =
            this->has_last_known_pose_ &&
            local_bounds_opt.has_value() &&
            utils::distance(cand.candidate_pose.translation, this->last_known_pose_.translation) <=
                local_bounds_opt->max_translation &&
            utils::abs(geometry::wrap_angle(cand.candidate_pose.yaw - this->last_known_pose_.yaw)) <=
                local_bounds_opt->max_yaw;

        if (is_local_seed && config.recovery_local_min_consistent_frames <= 1) {
            this->finalize_confirmed_recovery(
                cand,
                query_cones,
                landmarks,
                predicted_odometry,
                config,
                result,
                total_closures_verified
            );
            return;
        }

        PendingRecoveryHypothesis seed{
            .last_verified_frame = current_frame,
            .last_candidate_pose = cand.candidate_pose,
            .accumulated_travel_m = 0.0,
            .consistent_frames = 1,
            .consecutive_misses = 0,
            .is_local_seed = is_local_seed
        };
        record_unique_landmark_ids(seed.confirmed_landmark_ids, cand.correspondences);
        this->pending_ = std::move(seed);
    }

    result.candidates = std::move(merged_candidates);
}

} // namespace loop_closure

#include "loop_closure/global_relocalizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

namespace loop_closure {

void GlobalRelocalizer::evaluate(
    std::span<const QueryCone> query_cones,
    std::span<const mapping::GlobalLandmark> landmarks,
    uint64_t current_frame,
    const geometry::Pose2d& predicted_pose,
    const LoopClosureConfig& config,
    LoopClosureResult& result,
    size_t& total_candidates_evaluated,
    size_t& total_closures_verified,
    size_t& total_ambiguous_rejected,
    bool use_local_step_delta,
    std::optional<geometry::Pose2d> local_step_delta,
    std::optional<uint64_t> min_landmark_age_override
) {
    if (use_local_step_delta && this->pending_.has_value() && local_step_delta.has_value()) {
        this->pending_->pending_local_delta =
            this->pending_->pending_local_delta.compose(*local_step_delta);
    }

    const size_t min_global_inliers =
        std::max(config.min_verified_inliers, config.global_reloc_min_inliers);
    if (query_cones.size() < min_global_inliers) {
        if (this->pending_.has_value()) {
            ++this->pending_->consecutive_misses;
            if (this->pending_->consecutive_misses > config.global_reloc_max_consecutive_misses) {
                this->pending_.reset();
            }
        }
        return;
    }

    const ConstellationSearchPolicy global_policy =
        ConstellationSearchPolicy::loop_closure_global(config, min_landmark_age_override);

    // Step 1: If we already have a pending global hypothesis, propagate it via odometry
    // and verify directly against the nearby map landmarks in O(1) time.
    if (this->pending_.has_value()) {
        PendingGlobalRelocalization& pending = *this->pending_;
        const bool frame_gap_ok =
            (current_frame > pending.last_verified_frame) &&
            (current_frame <=
             pending.last_verified_frame + config.global_reloc_temporal_max_frame_gap);
        if (!frame_gap_ok) {
            this->pending_.reset();
        } else {
            const geometry::Pose2d odom_delta = use_local_step_delta
                ? pending.pending_local_delta
                : geometry::Pose2d::between(pending.last_predicted_pose, predicted_pose);
            const geometry::Pose2d expected_pose =
                pending.last_candidate_pose.compose(odom_delta);
            if (std::optional<LoopClosureCandidate> verified = verify_propagated_pose_candidate(
                    expected_pose,
                    predicted_pose,
                    query_cones,
                    landmarks,
                    current_frame,
                    global_policy,
                    config.global_reloc_temporal_trans_tol,
                    config.global_reloc_temporal_yaw_tol,
                    config
                )) {
                const double step_m = utils::siValue(utils::norm(odom_delta.translation));
                if (std::isfinite(step_m) &&
                    step_m <= utils::siValue(config.max_valid_odometry_step)) {
                    pending.accumulated_travel_m += step_m;
                }
                pending.last_verified_frame = current_frame;
                pending.last_predicted_pose = predicted_pose;
                pending.last_candidate_pose = verified->candidate_pose;
                pending.pending_local_delta = geometry::Pose2d::identity();
                ++pending.consistent_frames;
                pending.consecutive_misses = 0;
                record_unique_landmark_ids(
                    pending.confirmed_landmark_ids,
                    verified->correspondences
                );

                const double min_travel_m =
                    utils::siValue(config.global_reloc_min_confirmation_travel);
                const bool has_enough_frames =
                    pending.consistent_frames >= config.global_reloc_min_consistent_frames;
                const bool has_enough_travel =
                    pending.accumulated_travel_m >= min_travel_m;
                const bool has_enough_landmarks =
                    pending.confirmed_landmark_ids.size() >=
                        config.global_reloc_min_unique_landmarks ||
                    (pending.consistent_frames >=
                         config.global_reloc_min_consistent_frames + 1 &&
                     pending.confirmed_landmark_ids.size() >= min_global_inliers);

                if (has_enough_frames && has_enough_travel && has_enough_landmarks) {
                    this->pending_.reset();
                    ++total_closures_verified;
                    populate_accepted_closure_result(result, *verified, current_frame);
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

    // Step 2: No active pending hypothesis — run a full-map constellation search to seed one.
    ConstellationSearchOutcome attempt = run_global_constellation_search(
        query_cones,
        landmarks,
        current_frame,
        predicted_pose,
        global_policy,
        config
    );
    result.diagnostics.candidate_landmarks_count =
        std::max(result.diagnostics.candidate_landmarks_count, attempt.map_landmarks_count);
    result.diagnostics.raw_pair_hypotheses_count += attempt.raw_hypotheses_count;
    result.diagnostics.distinct_candidates_count += attempt.clusters_count;
    total_candidates_evaluated += attempt.clusters_count;
    if (attempt.status == LoopClosureStatus::RejectedAmbiguousPattern) {
        ++total_ambiguous_rejected;
    }

    if (attempt.status == LoopClosureStatus::Verified && !attempt.candidates.empty()) {
        const LoopClosureCandidate& cand = attempt.candidates.front();
        PendingGlobalRelocalization seed{
            .last_verified_frame = current_frame,
            .last_predicted_pose = predicted_pose,
            .last_candidate_pose = cand.candidate_pose,
            .pending_local_delta = geometry::Pose2d::identity(),
            .accumulated_travel_m = 0.0,
            .consistent_frames = 1,
            .consecutive_misses = 0
        };
        record_unique_landmark_ids(seed.confirmed_landmark_ids, cand.correspondences);
        this->pending_ = std::move(seed);
    }

    // Do not publish LoopClosureStatus::Verified until multi-frame/multi-meter temporal
    // confirmation succeeds; only surface rejection diagnostics when seeding.
    if (result.status == LoopClosureStatus::Inactive &&
        attempt.status != LoopClosureStatus::Verified) {
        result.status = attempt.status;
        result.diagnostics.status = attempt.status;
    }
    if (result.candidates.empty()) {
        result.candidates = std::move(attempt.candidates);
    }
}

} // namespace loop_closure

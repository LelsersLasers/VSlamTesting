#include "loop_closure/global_relocalizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

namespace loop_closure {

namespace {

// Appends unique confirmed landmark IDs from a set of verified correspondences.
void record_unique_landmark_ids(
    std::vector<utils::LandmarkId>& unique_ids,
    std::span<const VerifiedLandmarkCorrespondence> correspondences
) {
    for (const VerifiedLandmarkCorrespondence& c : correspondences) {
        if (std::ranges::find(unique_ids, c.landmark_id) == unique_ids.end()) {
            unique_ids.push_back(c.landmark_id);
        }
    }
}

// Evaluates a single odometry-propagated global relocalization pose directly against nearby map landmarks.
[[nodiscard]] std::optional<LoopClosureCandidate> verify_propagated_global_candidate(
    const geometry::Pose2d& expected_pose,
    const geometry::Pose2d& predicted_pose,
    std::span<const QueryCone> query_cones,
    std::span<const mapping::GlobalLandmark> landmarks,
    uint64_t current_frame,
    const LoopClosureConfig& config
) {
    const std::vector<HistoricalLandmark> all_landmarks =
        collect_all_confirmed_map_landmarks(landmarks, current_frame, config);
    const double local_eval_radius_m =
        utils::siValue(config.max_query_cone_range + config.global_local_range_margin);
    const std::vector<HistoricalLandmark> nearby = filter_landmarks_near_pose(
        all_landmarks,
        utils::siValue(expected_pose.translation),
        local_eval_radius_m
    );
    if (nearby.size() < config.min_constellation_landmarks) {
        return std::nullopt;
    }

    const double exp_yaw_rad = utils::siValue(expected_pose.yaw);
    const PoseCluster seed_cluster{
        .sum_translation_m = utils::siValue(expected_pose.translation),
        .sum_cos_yaw = std::cos(exp_yaw_rad),
        .sum_sin_yaw = std::sin(exp_yaw_rad),
        .count = 1
    };
    const PoseCorrectionBounds default_bounds{
        .max_translation = config.max_pose_translation_correction,
        .max_yaw = config.max_pose_yaw_correction
    };
    LoopClosureCandidate cand = evaluate_and_refine_candidate(
        seed_cluster,
        predicted_pose,
        query_cones,
        nearby,
        default_bounds,
        config,
        false
    );

    const VerificationThresholds global_thresh = VerificationThresholds::global_from(config);
    const size_t global_den = std::max<size_t>(1, config.min_inlier_denominator);
    const size_t min_req_inliers = std::max(
        global_thresh.min_verified_inliers,
        (query_cones.size() * config.min_inlier_numerator + global_den - 1) / global_den
    );
    if (cand.inlier_count < min_req_inliers ||
        !cand.has_cross_track_diversity ||
        cand.spatial_spread < config.min_constellation_spread ||
        cand.lateral_span < config.min_lateral_span ||
        cand.rms_residual > global_thresh.max_verified_rms_residual) {
        return std::nullopt;
    }

    const utils::Length trans_err =
        utils::distance(cand.candidate_pose.translation, expected_pose.translation);
    const utils::Angle yaw_err = utils::abs(
        geometry::wrap_angle(cand.candidate_pose.yaw - expected_pose.yaw)
    );
    if (trans_err > config.global_reloc_temporal_trans_tol ||
        yaw_err > config.global_reloc_temporal_yaw_tol) {
        return std::nullopt;
    }

    cand.accepted = true;
    cand.status = LoopClosureStatus::Verified;
    return cand;
}

struct GlobalRelocalizationAttempt {
    LoopClosureStatus status{LoopClosureStatus::RejectedInsufficientInliers};
    size_t map_landmarks_count{0};
    size_t raw_hypotheses_count{0};
    size_t clusters_count{0};
    std::vector<LoopClosureCandidate> candidates{};
};

// Evaluates global full-map constellation candidates independent of the drifted odometry prediction.
[[nodiscard]] GlobalRelocalizationAttempt evaluate_global_map_relocalization(
    std::span<const QueryCone> query_cones,
    std::span<const mapping::GlobalLandmark> landmarks,
    uint64_t current_frame,
    const geometry::Pose2d& predicted_pose,
    const LoopClosureConfig& config
) {
    GlobalRelocalizationAttempt attempt;
    const std::vector<HistoricalLandmark> all_landmarks =
        collect_all_confirmed_map_landmarks(landmarks, current_frame, config);
    attempt.map_landmarks_count = all_landmarks.size();
    if (all_landmarks.size() < config.min_constellation_landmarks) {
        return attempt;
    }

    const std::vector<RawPoseHypothesis> raw_hypotheses =
        generate_global_pair_hypotheses(query_cones, all_landmarks, config);
    attempt.raw_hypotheses_count = raw_hypotheses.size();
    if (raw_hypotheses.empty()) {
        return attempt;
    }

    std::vector<PoseCluster> clusters = cluster_raw_hypotheses(
        raw_hypotheses,
        config.hypothesis_cluster_radius,
        config.hypothesis_cluster_yaw
    );

    // Pre-rank by hypothesis vote count before scoring the top clusters against local map neighborhoods.
    const size_t max_pre_score_clusters = std::max<size_t>(1, config.global_max_pre_score_clusters);
    if (clusters.size() > max_pre_score_clusters) {
        std::ranges::partial_sort(
            clusters,
            clusters.begin() + static_cast<std::ptrdiff_t>(max_pre_score_clusters),
            [](const PoseCluster& a, const PoseCluster& b) { return a.count > b.count; }
        );
        clusters.resize(max_pre_score_clusters);
    }

    const double local_eval_radius_m =
        utils::siValue(config.max_query_cone_range + config.global_local_range_margin);
    for (PoseCluster& cl : clusters) {
        const std::vector<HistoricalLandmark> nearby =
            filter_landmarks_near_pose(all_landmarks, cl.mean_translation_m(), local_eval_radius_m);
        score_pose_cluster(cl, query_cones, nearby, config);
    }
    sort_pose_clusters(clusters);

    attempt.clusters_count = clusters.size();
    const size_t max_eval =
        std::min(clusters.size(), std::max<size_t>(2, config.global_reloc_max_clusters));
    attempt.candidates.reserve(max_eval);
    const PoseCorrectionBounds default_bounds{
        .max_translation = config.max_pose_translation_correction,
        .max_yaw = config.max_pose_yaw_correction
    };
    for (size_t i = 0; i < max_eval; ++i) {
        const std::vector<HistoricalLandmark> nearby = filter_landmarks_near_pose(
            all_landmarks,
            clusters[i].mean_translation_m(),
            local_eval_radius_m
        );
        attempt.candidates.push_back(evaluate_and_refine_candidate(
            clusters[i],
            predicted_pose,
            query_cones,
            nearby,
            default_bounds,
            config,
            false
        ));
    }

    sort_refined_candidates(attempt.candidates);
    attempt.status = classify_candidates_and_reject_ambiguity(
        attempt.candidates,
        query_cones.size(),
        VerificationThresholds::global_from(config),
        config
    );
    return attempt;
}

} // namespace

void GlobalRelocalizer::evaluate(
    std::span<const QueryCone> query_cones,
    std::span<const mapping::GlobalLandmark> landmarks,
    uint64_t current_frame,
    const geometry::Pose2d& predicted_pose,
    const LoopClosureConfig& config,
    LoopClosureResult& result,
    size_t& total_candidates_evaluated,
    size_t& total_closures_verified,
    size_t& total_ambiguous_rejected
) {
    const size_t min_global_inliers =
        std::max(config.min_verified_inliers, config.global_reloc_min_inliers);
    if (query_cones.size() < min_global_inliers) {
        return;
    }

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
            const geometry::Pose2d odom_delta = geometry::Pose2d::between(
                pending.last_predicted_pose,
                predicted_pose
            );
            const geometry::Pose2d expected_pose =
                pending.last_candidate_pose.compose(odom_delta);
            if (std::optional<LoopClosureCandidate> verified =
                    verify_propagated_global_candidate(
                        expected_pose,
                        predicted_pose,
                        query_cones,
                        landmarks,
                        current_frame,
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
    GlobalRelocalizationAttempt attempt = evaluate_global_map_relocalization(
        query_cones,
        landmarks,
        current_frame,
        predicted_pose,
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

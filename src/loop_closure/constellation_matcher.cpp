#include "loop_closure/constellation_matcher.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>

#include <Eigen/LU>

#include "geometry/covariance.hpp"
#include "geometry/kabsch.hpp"
#include "tracking/hungarian.hpp"

namespace loop_closure {

namespace {

// Ordered pair of nearby map landmarks indexed by Euclidean baseline distance for fast global matching.
struct IndexedMapPair {
    double dist_m{0.0};
    double ang_w_rad{0.0};
    size_t j1{0};
    size_t j2{0};
    double yaw1_rad{0.0};
    double yaw2_rad{0.0};
};

// Computes a soft color-evidence dissimilarity penalty from accumulated ColorEvidence vectors.
[[nodiscard]] double compute_color_evidence_dissimilarity(
    const utils::ColorEvidence& a,
    utils::ConeColor col_a,
    const utils::ColorEvidence& b,
    utils::ConeColor col_b,
    const LoopClosureConfig& config
) noexcept {
    if (col_a == utils::ConeColor::Unknown ||
        col_b == utils::ConeColor::Unknown) {
        return config.unknown_color_evidence_penalty;
    }
    double norm_a_sq = 0.0;
    double norm_b_sq = 0.0;
    double dot_ab = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        norm_a_sq += a[i] * a[i];
        norm_b_sq += b[i] * b[i];
        dot_ab += a[i] * b[i];
    }
    if (norm_a_sq <= 1.0e-9 || norm_b_sq <= 1.0e-9) {
        return (col_a == col_b) ? 0.0 : config.uninformative_color_mismatch_penalty;
    }
    const double cosine =
        std::clamp(dot_ab / std::sqrt(norm_a_sq * norm_b_sq), 0.0, 1.0);
    return config.max_color_cosine_penalty * (1.0 - cosine);
}

// Solves 1-to-1 gated assignment between query local cones and historical landmarks at a trial vehicle pose.
[[nodiscard]] std::vector<std::pair<size_t, size_t>> match_one_to_one_correspondences(
    const geometry::Pose2d& trial_pose,
    std::span<const QueryCone> query_cones,
    std::span<const HistoricalLandmark> candidate_landmarks,
    const LoopClosureConfig& config,
    std::optional<utils::Angle> max_heading_diff_override = std::nullopt
) {
    const auto num_q = static_cast<Eigen::Index>(query_cones.size());
    const auto num_l = static_cast<Eigen::Index>(candidate_landmarks.size());
    constexpr double inf = std::numeric_limits<double>::infinity();
    Eigen::MatrixXd cost_mat = Eigen::MatrixXd::Constant(num_q, num_l, inf);

    const Eigen::Matrix2d rot = trial_pose.rotation_matrix();
    const Eigen::Vector2d trans_m = utils::siValue(trial_pose.translation);
    const double yaw_rad = utils::siValue(trial_pose.yaw);
    const double max_euclid_m = utils::siValue(config.verification_inlier_radius);
    const double max_maha = config.verification_mahalanobis_gate;
    const double max_heading_diff_rad = utils::siValue(
        max_heading_diff_override.value_or(config.max_verification_heading_diff)
    );

    for (size_t i = 0; i < query_cones.size(); ++i) {
        const QueryCone& qc = query_cones[i];
        const Eigen::Vector2d pw_pred = trans_m + rot * qc.local_pos_m;
        const Eigen::Matrix2d world_obs_cov = rot * qc.local_cov_m2 * rot.transpose();
        const double r_loc = qc.local_pos_m.norm();

        for (size_t j = 0; j < candidate_landmarks.size(); ++j) {
            const HistoricalLandmark& hlm = candidate_landmarks[j];
            if (!utils::are_cone_colors_compatible(qc.color, hlm.color)) {
                continue;
            }
            const double ref_yaw = hlm.landmark->find_pass1_vehicle_yaw_at_range(
                r_loc,
                config.reobservation_min_frame_gap
            );
            if (std::abs(wrap_angle_rad(yaw_rad - ref_yaw)) > max_heading_diff_rad) {
                continue;
            }

            const Eigen::Vector2d res_m = pw_pred - hlm.world_pos_m;
            const double d_euclid = res_m.norm();
            if (d_euclid > max_euclid_m) {
                continue;
            }

            Eigen::Matrix2d s_cov = hlm.world_cov_m2 + world_obs_cov;
            s_cov.diagonal().array() += config.correspondence_cov_diagonal_floor_m2;
            const std::optional<double> d_maha =
                geometry::mahalanobis_distance_2d(res_m, s_cov);
            if (!d_maha.has_value() || *d_maha > max_maha) {
                continue;
            }

            const double color_pen = compute_color_evidence_dissimilarity(
                qc.color_evidence,
                qc.color,
                hlm.color_evidence,
                hlm.color,
                config
            );
            cost_mat(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
                d_euclid * d_euclid +
                config.correspondence_mahalanobis_weight * (*d_maha) +
                color_pen;
        }
    }

    const double max_valid_cost =
        max_euclid_m * max_euclid_m +
        config.correspondence_mahalanobis_weight * max_maha +
        config.correspondence_max_color_cost_allowance;
    const std::vector<tracking::AssignmentPair> pairs =
        tracking::solve_hungarian(cost_mat, max_valid_cost);
    std::vector<std::pair<size_t, size_t>> matched;
    matched.reserve(pairs.size());
    for (const tracking::AssignmentPair& p : pairs) {
        matched.emplace_back(p.row, p.col);
    }
    return matched;
}

// Refines a trial vehicle pose over matched 1-to-1 correspondences using shared inverse-variance
// weighted Kabsch SVD. Returns std::nullopt when the refined SE(2) pose violates the bounds.
[[nodiscard]] std::optional<geometry::Pose2d> refine_candidate_pose_weighted_se2(
    const geometry::Pose2d& initial_pose,
    const geometry::Pose2d& predicted_pose,
    std::span<const std::pair<size_t, size_t>> matches,
    std::span<const QueryCone> query_cones,
    std::span<const HistoricalLandmark> candidate_landmarks,
    const PoseCorrectionBounds& bounds,
    const LoopClosureConfig& config,
    bool constrain_to_prediction
) noexcept {
    if (matches.size() < 2) {
        return initial_pose;
    }

    std::vector<Eigen::Vector2d> src_pts;
    std::vector<Eigen::Vector2d> dst_pts;
    std::vector<double> weights;
    src_pts.reserve(matches.size());
    dst_pts.reserve(matches.size());
    weights.reserve(matches.size());

    for (const auto& [q_idx, l_idx] : matches) {
        const double var_m2 = std::max(
            config.kabsch_min_point_variance_m2,
            query_cones[q_idx].local_cov_m2.trace() +
                candidate_landmarks[l_idx].world_cov_m2.trace()
        );
        src_pts.push_back(query_cones[q_idx].local_pos_m);
        dst_pts.push_back(candidate_landmarks[l_idx].world_pos_m);
        weights.push_back(1.0 / var_m2);
    }

    const std::optional<geometry::Pose2d> solved_opt =
        geometry::solve_weighted_kabsch_se2(src_pts, dst_pts, weights);
    if (!solved_opt.has_value()) {
        return initial_pose;
    }

    const geometry::Pose2d& ref_pose = constrain_to_prediction ? predicted_pose : initial_pose;
    const double max_yaw_corr = constrain_to_prediction
        ? utils::siValue(bounds.max_yaw)
        : utils::siValue(config.global_reloc_local_refine_yaw_limit);
    const double max_trans_limit_m = constrain_to_prediction
        ? utils::siValue(bounds.max_translation)
        : utils::siValue(config.global_reloc_local_refine_trans_limit);

    const double raw_dyaw =
        wrap_angle_rad(utils::siValue(solved_opt->yaw) - utils::siValue(ref_pose.yaw));
    if (std::abs(raw_dyaw) > max_yaw_corr) {
        return std::nullopt;
    }
    const double trans_shift_m = utils::siValue(
        utils::distance(solved_opt->translation, ref_pose.translation)
    );
    if (trans_shift_m > max_trans_limit_m) {
        return std::nullopt;
    }
    return *solved_opt;
}

// Returns true if two candidates represent genuinely distinct pose hypotheses or landmark assignments
// (e.g., shifting one cone pair forward/backward along a periodic track pattern).
[[nodiscard]] bool are_distinct_competing_candidates(
    const LoopClosureCandidate& best,
    const LoopClosureCandidate& alt,
    const LoopClosureConfig& config
) {
    const double pose_sep_m =
        utils::siValue(utils::distance(best.candidate_pose.translation, alt.candidate_pose.translation));
    if (pose_sep_m >= utils::siValue(config.distinct_hypothesis_separation)) {
        return true;
    }
    if (best.correspondences.empty() || alt.correspondences.empty()) {
        return false;
    }
    size_t identical_pairs = 0;
    for (const VerifiedLandmarkCorrespondence& c_best : best.correspondences) {
        for (const VerifiedLandmarkCorrespondence& c_alt : alt.correspondences) {
            if (c_best.track_id == c_alt.track_id &&
                c_best.landmark_id == c_alt.landmark_id) {
                ++identical_pairs;
                break;
            }
        }
    }
    const size_t min_len =
        std::min(best.correspondences.size(), alt.correspondences.size());
    return static_cast<double>(identical_pairs) <
           config.competing_candidate_min_overlap_ratio * static_cast<double>(min_len);
}

} // namespace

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

std::vector<QueryCone> collect_query_cones(
    std::span<const tracking::ConeTrack> tracks,
    const LoopClosureConfig& config,
    std::optional<uint32_t> min_track_hits_override
) {
    const double max_range_m = utils::siValue(config.max_query_cone_range);
    const uint32_t min_hits = min_track_hits_override.value_or(config.min_query_track_hits);
    std::vector<QueryCone> query_cones;
    query_cones.reserve(tracks.size());

    for (const tracking::ConeTrack& t : tracks) {
        if (t.missed_frames > 0 ||
            !t.matched_detection_id.has_value() ||
            t.total_hits < min_hits) {
            continue;
        }
        const Eigen::Vector2d pos_m = utils::siValue(t.latest_observation.position);
        const Eigen::Matrix2d cov_m2 = utils::siValue(t.latest_observation.covariance);
        if (pos_m.norm() > max_range_m ||
            cov_m2.trace() > config.max_query_cone_variance_m2) {
            continue;
        }
        const utils::ConeColor col =
            (t.latest_observation.color != utils::ConeColor::Unknown)
                ? t.latest_observation.color
                : t.color;
        query_cones.push_back(QueryCone{
            .track_id = t.id,
            .detection_id = *t.matched_detection_id,
            .local_pos_m = pos_m,
            .local_cov_m2 = cov_m2,
            .color = col,
            .color_evidence = t.color_evidence,
            .confidence = t.latest_observation.confidence
        });
    }
    return query_cones;
}

std::vector<HistoricalLandmark> collect_candidate_landmarks(
    std::span<const mapping::GlobalLandmark> landmarks,
    uint64_t current_frame,
    const Eigen::Vector2d& predicted_pos_m,
    double predicted_yaw_rad,
    const LoopClosureConfig& config,
    std::optional<utils::Length> search_radius_override,
    std::optional<ConstellationSearchPolicy> policy_override
) {
    const double max_radius_m = utils::siValue(
        search_radius_override.value_or(config.candidate_search_radius)
    );
    const uint64_t min_age_frames = policy_override.has_value()
        ? policy_override->min_landmark_age_frames
        : config.reobservation_min_frame_gap;
    const double max_dyaw_rad = utils::siValue(
        policy_override.has_value()
            ? policy_override->max_candidate_heading_diff
            : config.max_candidate_heading_diff
    );

    std::vector<HistoricalLandmark> candidates;
    for (const mapping::GlobalLandmark& lm : landmarks) {
        if (lm.status != mapping::LandmarkStatus::Confirmed ||
            lm.observation_history.empty()) {
            continue;
        }
        if (current_frame < lm.created_frame + min_age_frames) {
            continue;
        }
        const Eigen::Vector2d pw_m = utils::siValue(lm.position);
        const double dist_to_veh_m = (pw_m - predicted_pos_m).norm();
        if (dist_to_veh_m > max_radius_m) {
            continue;
        }
        const double pass1_yaw_rad = lm.find_pass1_vehicle_yaw_at_range(
            dist_to_veh_m,
            config.reobservation_min_frame_gap
        );
        if (std::abs(wrap_angle_rad(predicted_yaw_rad - pass1_yaw_rad)) > max_dyaw_rad) {
            continue;
        }
        candidates.push_back(HistoricalLandmark{
            .landmark = &lm,
            .world_pos_m = pw_m,
            .world_cov_m2 = utils::siValue(lm.marginal_covariance),
            .color = lm.color,
            .color_evidence = lm.color_evidence
        });
    }
    return candidates;
}

std::vector<HistoricalLandmark> collect_all_confirmed_map_landmarks(
    std::span<const mapping::GlobalLandmark> landmarks,
    uint64_t current_frame,
    const LoopClosureConfig& config,
    std::optional<uint64_t> min_landmark_age_override
) {
    const uint64_t min_age_frames =
        min_landmark_age_override.value_or(config.reobservation_min_frame_gap);
    std::vector<HistoricalLandmark> all_landmarks;
    all_landmarks.reserve(landmarks.size());
    for (const mapping::GlobalLandmark& lm : landmarks) {
        if (lm.status != mapping::LandmarkStatus::Confirmed ||
            lm.observation_history.empty()) {
            continue;
        }
        if (current_frame < lm.created_frame + min_age_frames) {
            continue;
        }
        all_landmarks.push_back(HistoricalLandmark{
            .landmark = &lm,
            .world_pos_m = utils::siValue(lm.position),
            .world_cov_m2 = utils::siValue(lm.marginal_covariance),
            .color = lm.color,
            .color_evidence = lm.color_evidence
        });
    }
    return all_landmarks;
}

std::vector<HistoricalLandmark> filter_landmarks_near_pose(
    std::span<const HistoricalLandmark> all_landmarks,
    const Eigen::Vector2d& center_pos_m,
    double radius_m
) {
    const double radius_sq = radius_m * radius_m;
    std::vector<HistoricalLandmark> nearby;
    nearby.reserve(32);
    for (const HistoricalLandmark& hlm : all_landmarks) {
        if ((hlm.world_pos_m - center_pos_m).squaredNorm() <= radius_sq) {
            nearby.push_back(hlm);
        }
    }
    return nearby;
}

std::vector<RawPoseHypothesis> generate_local_pair_hypotheses(
    std::span<const QueryCone> query_cones,
    std::span<const HistoricalLandmark> candidate_landmarks,
    const Eigen::Vector2d& predicted_pos_m,
    double predicted_yaw_rad,
    const PoseCorrectionBounds& bounds,
    const LoopClosureConfig& config
) {
    const double min_baseline_m = utils::siValue(config.min_pair_baseline);
    const double max_dist_mismatch_m = utils::siValue(config.max_pair_distance_mismatch);
    const double max_trans_corr_m = utils::siValue(bounds.max_translation);
    const double max_yaw_corr_rad = utils::siValue(bounds.max_yaw);

    std::vector<RawPoseHypothesis> hypotheses;
    for (size_t i1 = 0; i1 < query_cones.size(); ++i1) {
        for (size_t i2 = i1 + 1; i2 < query_cones.size(); ++i2) {
            const Eigen::Vector2d dp_loc =
                query_cones[i2].local_pos_m - query_cones[i1].local_pos_m;
            const double d_loc = dp_loc.norm();
            if (d_loc < min_baseline_m) {
                continue;
            }
            const double ang_loc = std::atan2(dp_loc.y(), dp_loc.x());

            for (size_t j1 = 0; j1 < candidate_landmarks.size(); ++j1) {
                if (!utils::are_cone_colors_compatible(
                        query_cones[i1].color,
                        candidate_landmarks[j1].color
                    )) {
                    continue;
                }
                for (size_t j2 = 0; j2 < candidate_landmarks.size(); ++j2) {
                    if (j1 == j2 ||
                        !utils::are_cone_colors_compatible(
                            query_cones[i2].color,
                            candidate_landmarks[j2].color
                        )) {
                        continue;
                    }
                    const Eigen::Vector2d dp_w =
                        candidate_landmarks[j2].world_pos_m -
                        candidate_landmarks[j1].world_pos_m;
                    const double d_w = dp_w.norm();
                    if (std::abs(d_loc - d_w) > max_dist_mismatch_m) {
                        continue;
                    }

                    const double ang_w = std::atan2(dp_w.y(), dp_w.x());
                    const double cand_yaw = wrap_angle_rad(ang_w - ang_loc);
                    if (std::abs(wrap_angle_rad(cand_yaw - predicted_yaw_rad)) > max_yaw_corr_rad) {
                        continue;
                    }

                    const Eigen::Matrix2d rot =
                        geometry::Pose2d{.yaw = utils::angle(cand_yaw)}.rotation_matrix();
                    const Eigen::Vector2d cand_t = 0.5 * (
                        (candidate_landmarks[j1].world_pos_m - rot * query_cones[i1].local_pos_m) +
                        (candidate_landmarks[j2].world_pos_m - rot * query_cones[i2].local_pos_m)
                    );
                    if ((cand_t - predicted_pos_m).norm() > max_trans_corr_m) {
                        continue;
                    }

                    hypotheses.push_back(RawPoseHypothesis{
                        .translation_m = cand_t,
                        .yaw_rad = cand_yaw
                    });
                }
            }
        }
    }
    return hypotheses;
}

std::vector<RawPoseHypothesis> generate_global_pair_hypotheses(
    std::span<const QueryCone> query_cones,
    std::span<const HistoricalLandmark> all_landmarks,
    const LoopClosureConfig& config,
    std::optional<utils::Angle> max_heading_diff_override
) {
    if (query_cones.size() < 2 || all_landmarks.size() < 2) {
        return {};
    }

    // Select up to global_reloc_max_query_cones closest cones to keep pairwise search bounded.
    std::vector<size_t> q_indices(query_cones.size());
    for (size_t i = 0; i < query_cones.size(); ++i) {
        q_indices[i] = i;
    }
    std::ranges::sort(q_indices, [&](size_t a, size_t b) {
        return query_cones[a].local_pos_m.squaredNorm() <
               query_cones[b].local_pos_m.squaredNorm();
    });
    const size_t max_q = std::max<size_t>(2, config.global_reloc_max_query_cones);
    if (q_indices.size() > max_q) {
        q_indices.resize(max_q);
    }

    const double min_baseline_m = utils::siValue(config.min_pair_baseline);
    const double max_dist_mismatch_m =
        utils::siValue(config.global_reloc_max_pair_distance_mismatch);
    const double max_heading_diff_rad = utils::siValue(
        max_heading_diff_override.value_or(config.max_candidate_heading_diff)
    );

    double max_query_pair_dist_m = 0.0;
    for (size_t a = 0; a < q_indices.size(); ++a) {
        for (size_t b = a + 1; b < q_indices.size(); ++b) {
            const double d =
                (query_cones[q_indices[b]].local_pos_m - query_cones[q_indices[a]].local_pos_m)
                    .norm();
            max_query_pair_dist_m = std::max(max_query_pair_dist_m, d);
        }
    }
    if (max_query_pair_dist_m < min_baseline_m) {
        return {};
    }

    const double max_map_pair_dist_m = max_query_pair_dist_m + max_dist_mismatch_m;
    const double max_map_pair_dist_sq = max_map_pair_dist_m * max_map_pair_dist_m;
    const double min_map_pair_dist_m = std::max(0.0, min_baseline_m - max_dist_mismatch_m);
    const double min_map_pair_dist_sq = min_map_pair_dist_m * min_map_pair_dist_m;

    const double nominal_lookup_range_m =
        utils::siValue(config.global_nominal_lookup_range);
    std::vector<double> lm_pass1_yaws(all_landmarks.size(), 0.0);
    for (size_t j = 0; j < all_landmarks.size(); ++j) {
        lm_pass1_yaws[j] = all_landmarks[j].landmark->find_pass1_vehicle_yaw_at_range(
            nominal_lookup_range_m,
            config.reobservation_min_frame_gap
        );
    }

    std::vector<IndexedMapPair> map_pairs;
    map_pairs.reserve(all_landmarks.size() * 16);
    for (size_t j1 = 0; j1 < all_landmarks.size(); ++j1) {
        for (size_t j2 = 0; j2 < all_landmarks.size(); ++j2) {
            if (j1 == j2) {
                continue;
            }
            const Eigen::Vector2d dp_w =
                all_landmarks[j2].world_pos_m - all_landmarks[j1].world_pos_m;
            const double d_sq = dp_w.squaredNorm();
            if (d_sq < min_map_pair_dist_sq || d_sq > max_map_pair_dist_sq) {
                continue;
            }
            map_pairs.push_back(IndexedMapPair{
                .dist_m = std::sqrt(d_sq),
                .ang_w_rad = std::atan2(dp_w.y(), dp_w.x()),
                .j1 = j1,
                .j2 = j2,
                .yaw1_rad = lm_pass1_yaws[j1],
                .yaw2_rad = lm_pass1_yaws[j2]
            });
        }
    }
    std::ranges::sort(map_pairs, {}, &IndexedMapPair::dist_m);

    std::vector<RawPoseHypothesis> hypotheses;
    for (size_t a = 0; a < q_indices.size(); ++a) {
        const QueryCone& qc1 = query_cones[q_indices[a]];
        for (size_t b = a + 1; b < q_indices.size(); ++b) {
            const QueryCone& qc2 = query_cones[q_indices[b]];
            const Eigen::Vector2d dp_loc = qc2.local_pos_m - qc1.local_pos_m;
            const double d_loc = dp_loc.norm();
            if (d_loc < min_baseline_m) {
                continue;
            }
            const double ang_loc = std::atan2(dp_loc.y(), dp_loc.x());

            const auto lo = std::ranges::lower_bound(
                map_pairs,
                d_loc - max_dist_mismatch_m,
                {},
                &IndexedMapPair::dist_m
            );
            const auto hi = std::ranges::upper_bound(
                map_pairs,
                d_loc + max_dist_mismatch_m,
                {},
                &IndexedMapPair::dist_m
            );
            for (auto it = lo; it != hi; ++it) {
                const HistoricalLandmark& h1 = all_landmarks[it->j1];
                const HistoricalLandmark& h2 = all_landmarks[it->j2];
                if (!utils::are_cone_colors_compatible(qc1.color, h1.color) ||
                    !utils::are_cone_colors_compatible(qc2.color, h2.color)) {
                    continue;
                }
                const double cand_yaw = wrap_angle_rad(it->ang_w_rad - ang_loc);
                if (std::abs(wrap_angle_rad(cand_yaw - it->yaw1_rad)) > max_heading_diff_rad ||
                    std::abs(wrap_angle_rad(cand_yaw - it->yaw2_rad)) > max_heading_diff_rad) {
                    continue;
                }
                const Eigen::Matrix2d rot =
                    geometry::Pose2d{.yaw = utils::angle(cand_yaw)}.rotation_matrix();
                const Eigen::Vector2d cand_t = 0.5 * (
                    (h1.world_pos_m - rot * qc1.local_pos_m) +
                    (h2.world_pos_m - rot * qc2.local_pos_m)
                );
                hypotheses.push_back(RawPoseHypothesis{
                    .translation_m = cand_t,
                    .yaw_rad = cand_yaw
                });
            }
        }
    }
    return hypotheses;
}

std::vector<PoseCluster> cluster_raw_hypotheses(
    std::span<const RawPoseHypothesis> hypotheses,
    utils::Length cluster_radius,
    utils::Angle cluster_yaw
) {
    const double cluster_rad_m = utils::siValue(cluster_radius);
    const double cluster_yaw_rad = utils::siValue(cluster_yaw);

    std::vector<PoseCluster> clusters;
    for (const RawPoseHypothesis& hyp : hypotheses) {
        bool merged = false;
        for (PoseCluster& cl : clusters) {
            const double dt_m = (hyp.translation_m - cl.mean_translation_m()).norm();
            const double dyaw_rad = std::abs(wrap_angle_rad(hyp.yaw_rad - cl.mean_yaw_rad()));
            if (dt_m <= cluster_rad_m && dyaw_rad <= cluster_yaw_rad) {
                cl.sum_translation_m += hyp.translation_m;
                cl.sum_cos_yaw += std::cos(hyp.yaw_rad);
                cl.sum_sin_yaw += std::sin(hyp.yaw_rad);
                ++cl.count;
                merged = true;
                break;
            }
        }
        if (!merged) {
            clusters.push_back(PoseCluster{
                .sum_translation_m = hyp.translation_m,
                .sum_cos_yaw = std::cos(hyp.yaw_rad),
                .sum_sin_yaw = std::sin(hyp.yaw_rad),
                .count = 1
            });
        }
    }
    return clusters;
}

void score_pose_cluster(
    PoseCluster& cluster,
    std::span<const QueryCone> query_cones,
    std::span<const HistoricalLandmark> candidate_landmarks,
    const LoopClosureConfig& config,
    std::optional<utils::Angle> max_heading_diff_override
) noexcept {
    const Eigen::Vector2d cand_t = cluster.mean_translation_m();
    const double cand_yaw = cluster.mean_yaw_rad();
    const Eigen::Matrix2d rot =
        geometry::Pose2d{.yaw = utils::angle(cand_yaw)}.rotation_matrix();
    const double inlier_radius_m = utils::siValue(config.verification_inlier_radius);
    const double max_heading_diff_rad = utils::siValue(
        max_heading_diff_override.value_or(config.max_verification_heading_diff)
    );

    size_t inliers = 0;
    double cost = 0.0;
    for (const QueryCone& qc : query_cones) {
        const Eigen::Vector2d pw_pred = cand_t + rot * qc.local_pos_m;
        const double r_loc = qc.local_pos_m.norm();
        double min_d = std::numeric_limits<double>::infinity();
        for (const HistoricalLandmark& hlm : candidate_landmarks) {
            if (!utils::are_cone_colors_compatible(qc.color, hlm.color)) {
                continue;
            }
            const double ref_yaw = hlm.landmark->find_pass1_vehicle_yaw_at_range(
                r_loc,
                config.reobservation_min_frame_gap
            );
            if (std::abs(wrap_angle_rad(cand_yaw - ref_yaw)) > max_heading_diff_rad) {
                continue;
            }
            const double d = (pw_pred - hlm.world_pos_m).norm();
            if (d < min_d) {
                min_d = d;
            }
        }
        if (min_d <= inlier_radius_m) {
            ++inliers;
            cost += min_d * min_d;
        } else {
            cost += inlier_radius_m * inlier_radius_m;
        }
    }
    cluster.rough_inliers = inliers;
    cluster.rough_cost = cost;
}

void sort_pose_clusters(std::vector<PoseCluster>& clusters) noexcept {
    std::ranges::sort(clusters, [](const PoseCluster& a, const PoseCluster& b) {
        if (a.rough_inliers != b.rough_inliers) {
            return a.rough_inliers > b.rough_inliers;
        }
        if (std::abs(a.rough_cost - b.rough_cost) > 1.0e-6) {
            return a.rough_cost < b.rough_cost;
        }
        return a.count > b.count;
    });
}

LoopClosureCandidate evaluate_and_refine_candidate(
    const PoseCluster& cluster,
    const geometry::Pose2d& predicted_pose,
    std::span<const QueryCone> query_cones,
    std::span<const HistoricalLandmark> candidate_landmarks,
    const PoseCorrectionBounds& bounds,
    const LoopClosureConfig& config,
    bool constrain_to_prediction,
    std::optional<utils::Angle> max_heading_diff_override
) {
    const geometry::Pose2d seed_pose{
        .translation = utils::pos2d(cluster.mean_translation_m()),
        .yaw = utils::angle(cluster.mean_yaw_rad())
    };
    const std::vector<std::pair<size_t, size_t>> initial_matches =
        match_one_to_one_correspondences(
            seed_pose,
            query_cones,
            candidate_landmarks,
            config,
            max_heading_diff_override
        );
    const std::optional<geometry::Pose2d> refined_opt = refine_candidate_pose_weighted_se2(
        seed_pose,
        predicted_pose,
        initial_matches,
        query_cones,
        candidate_landmarks,
        bounds,
        config,
        constrain_to_prediction
    );
    if (!refined_opt.has_value()) {
        LoopClosureCandidate rejected;
        rejected.candidate_pose = seed_pose;
        rejected.pose_correction = geometry::Pose2d::between(predicted_pose, seed_pose);
        rejected.status = LoopClosureStatus::RejectedInsufficientInliers;
        return rejected;
    }
    const geometry::Pose2d refined_pose = *refined_opt;
    const std::vector<std::pair<size_t, size_t>> final_matches =
        match_one_to_one_correspondences(
            refined_pose,
            query_cones,
            candidate_landmarks,
            config,
            max_heading_diff_override
        );

    const Eigen::Matrix2d rot = refined_pose.rotation_matrix();
    const Eigen::Vector2d trans_m = utils::siValue(refined_pose.translation);
    const double gate_m = utils::siValue(config.verification_inlier_radius);

    LoopClosureCandidate cand;
    cand.candidate_pose = refined_pose;
    cand.pose_correction = geometry::Pose2d::between(predicted_pose, refined_pose);
    cand.correspondences.reserve(final_matches.size());

    std::vector<Eigen::Vector2d> inlier_local_pts;
    inlier_local_pts.reserve(final_matches.size());

    double sum_sq_res = 0.0;
    double sum_maha = 0.0;
    double total_cost = 0.0;
    double min_y_m = std::numeric_limits<double>::infinity();
    double max_y_m = -std::numeric_limits<double>::infinity();
    bool has_blue = false;
    bool has_yellow = false;
    bool has_orange = false;

    for (const auto& [q_idx, l_idx] : final_matches) {
        const QueryCone& qc = query_cones[q_idx];
        const HistoricalLandmark& hlm = candidate_landmarks[l_idx];

        const Eigen::Vector2d proj_w = trans_m + rot * qc.local_pos_m;
        const Eigen::Vector2d res_m = proj_w - hlm.world_pos_m;
        const double d_m = res_m.norm();
        Eigen::Matrix2d s_cov =
            hlm.world_cov_m2 + rot * qc.local_cov_m2 * rot.transpose();
        s_cov.diagonal().array() += config.correspondence_cov_diagonal_floor_m2;
        const double d_maha =
            geometry::mahalanobis_distance_2d(res_m, s_cov).value_or(0.0);
        const double color_pen = compute_color_evidence_dissimilarity(
            qc.color_evidence,
            qc.color,
            hlm.color_evidence,
            hlm.color,
            config
        );

        sum_sq_res += d_m * d_m;
        sum_maha += d_maha;
        total_cost +=
            d_m * d_m +
            config.correspondence_mahalanobis_weight * d_maha +
            color_pen;

        inlier_local_pts.push_back(qc.local_pos_m);
        min_y_m = std::min(min_y_m, qc.local_pos_m.y());
        max_y_m = std::max(max_y_m, qc.local_pos_m.y());

        const utils::ConeColor resolved_col =
            (qc.color != utils::ConeColor::Unknown) ? qc.color : hlm.color;
        if (resolved_col == utils::ConeColor::Blue) {
            has_blue = true;
        } else if (resolved_col == utils::ConeColor::Yellow) {
            has_yellow = true;
        } else if (utils::is_orange_family(resolved_col)) {
            has_orange = true;
        }

        cand.correspondences.push_back(VerifiedLandmarkCorrespondence{
            .track_id = qc.track_id,
            .detection_id = qc.detection_id,
            .landmark_id = hlm.landmark->id,
            .landmark_created_pose_id = hlm.landmark->created_pose_id,
            .landmark_created_frame = hlm.landmark->created_frame,
            .color = resolved_col,
            .local_position = utils::pos2d(qc.local_pos_m),
            .world_landmark_position = hlm.landmark->position,
            .projected_world_position = utils::pos2d(proj_w),
            .residual_distance = utils::length(d_m),
            .mahalanobis_distance = d_maha
        });
    }

    const size_t unmatched_count = query_cones.size() - final_matches.size();
    total_cost += static_cast<double>(unmatched_count) * (gate_m * gate_m);

    cand.inlier_count = final_matches.size();
    cand.rms_residual = utils::length(
        final_matches.empty()
            ? 0.0
            : std::sqrt(sum_sq_res / static_cast<double>(final_matches.size()))
    );
    cand.mean_mahalanobis = final_matches.empty()
        ? 0.0
        : (sum_maha / static_cast<double>(final_matches.size()));
    cand.total_cost = total_cost;
    cand.spatial_spread = geometry::compute_rms_point_spread(inlier_local_pts);
    cand.lateral_span = utils::length(
        (final_matches.size() >= 2 && max_y_m >= min_y_m) ? (max_y_m - min_y_m) : 0.0
    );
    cand.has_blue_and_yellow = has_blue && has_yellow;
    cand.has_cross_track_diversity =
        (has_blue && has_yellow) || ((has_blue || has_yellow) && has_orange);
    return cand;
}

void sort_refined_candidates(std::vector<LoopClosureCandidate>& candidates) noexcept {
    std::ranges::sort(
        candidates,
        [](const LoopClosureCandidate& a, const LoopClosureCandidate& b) {
            if (a.inlier_count != b.inlier_count) {
                return a.inlier_count > b.inlier_count;
            }
            return a.total_cost < b.total_cost;
        }
    );
}

LoopClosureStatus classify_candidates_and_reject_ambiguity(
    std::vector<LoopClosureCandidate>& candidates,
    size_t query_cones_count,
    const VerificationThresholds& thresholds,
    const LoopClosureConfig& config
) noexcept {
    if (candidates.empty()) {
        return LoopClosureStatus::RejectedInsufficientInliers;
    }

    const size_t den = std::max<size_t>(1, config.min_inlier_denominator);
    const size_t min_req_inliers = std::max(
        thresholds.min_verified_inliers,
        (query_cones_count * config.min_inlier_numerator + den - 1) / den
    );

    for (LoopClosureCandidate& cand : candidates) {
        if (cand.inlier_count < min_req_inliers) {
            cand.status = LoopClosureStatus::RejectedInsufficientInliers;
        } else if (!cand.has_cross_track_diversity ||
                   cand.spatial_spread < config.min_constellation_spread ||
                   cand.lateral_span < config.min_lateral_span) {
            cand.status = LoopClosureStatus::RejectedDegenerateArrangement;
        } else if (cand.rms_residual > thresholds.max_verified_rms_residual) {
            cand.status = LoopClosureStatus::RejectedHighResidual;
        } else {
            cand.status = LoopClosureStatus::Verified;
        }
    }

    size_t best_valid_idx = candidates.size();
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (candidates[i].status == LoopClosureStatus::Verified) {
            best_valid_idx = i;
            break;
        }
    }
    if (best_valid_idx == candidates.size()) {
        return candidates.front().status;
    }

    if (best_valid_idx != 0) {
        std::swap(candidates[0], candidates[best_valid_idx]);
    }
    LoopClosureCandidate& best = candidates.front();

    // Check against competing distinct hypotheses (e.g., periodic cone patterns along a straight or
    // slalom, or boundary partial-overlap hypotheses where a tight 3-cone true pose competes with a
    // high-residual shifted alias). Note `total_cost` already adds `gate_m^2` per unmatched query cone.
    const size_t min_competing_dof_inliers = std::min(
        config.min_competing_candidate_inliers,
        thresholds.min_verified_inliers
    );
    const double max_competing_cost =
        std::max(config.min_competing_candidate_cost, best.total_cost) *
        thresholds.ambiguous_cost_ratio_margin;
    for (size_t i = 1; i < candidates.size(); ++i) {
        LoopClosureCandidate& alt = candidates[i];
        if (alt.rms_residual > thresholds.max_verified_rms_residual ||
            alt.inlier_count < min_competing_dof_inliers ||
            alt.spatial_spread < config.min_constellation_spread ||
            alt.lateral_span < config.min_lateral_span) {
            continue;
        }
        if (!are_distinct_competing_candidates(best, alt, config)) {
            continue;
        }
        const bool comparable_inliers =
            (alt.inlier_count + config.competing_candidate_inlier_margin >= best.inlier_count);
        const bool tighter_partial_boundary_fit =
            (alt.inlier_count >= min_competing_dof_inliers) &&
            (alt.rms_residual < best.rms_residual);
        if ((comparable_inliers || tighter_partial_boundary_fit) &&
            alt.total_cost <= max_competing_cost) {
            best.status = LoopClosureStatus::RejectedAmbiguousPattern;
            alt.status = LoopClosureStatus::RejectedAmbiguousPattern;
            return LoopClosureStatus::RejectedAmbiguousPattern;
        }
    }

    best.accepted = true;
    best.status = LoopClosureStatus::Verified;
    return LoopClosureStatus::Verified;
}

ConstellationSearchOutcome run_local_constellation_search(
    std::span<const QueryCone> query_cones,
    std::span<const HistoricalLandmark> candidate_landmarks,
    const geometry::Pose2d& reference_pose,
    const PoseCorrectionBounds& bounds,
    const ConstellationSearchPolicy& policy,
    const LoopClosureConfig& config
) {
    ConstellationSearchOutcome outcome;
    outcome.map_landmarks_count = candidate_landmarks.size();
    if (candidate_landmarks.size() < config.min_constellation_landmarks ||
        query_cones.size() < policy.thresholds.min_verified_inliers) {
        return outcome;
    }

    const Eigen::Vector2d ref_pos_m = utils::siValue(reference_pose.translation);
    const double ref_yaw_rad = utils::siValue(reference_pose.yaw);

    const std::vector<RawPoseHypothesis> raw_hypotheses = generate_local_pair_hypotheses(
        query_cones,
        candidate_landmarks,
        ref_pos_m,
        ref_yaw_rad,
        bounds,
        config
    );
    outcome.raw_hypotheses_count = raw_hypotheses.size();
    if (raw_hypotheses.empty()) {
        return outcome;
    }

    std::vector<PoseCluster> clusters = cluster_raw_hypotheses(
        raw_hypotheses,
        config.hypothesis_cluster_radius,
        config.hypothesis_cluster_yaw
    );
    for (PoseCluster& cl : clusters) {
        score_pose_cluster(
            cl,
            query_cones,
            candidate_landmarks,
            config,
            policy.max_verification_heading_diff
        );
    }
    sort_pose_clusters(clusters);
    outcome.clusters_count = clusters.size();

    const size_t max_eval =
        std::min(clusters.size(), std::max<size_t>(2, config.max_published_candidates));
    outcome.candidates.reserve(max_eval);
    for (size_t i = 0; i < max_eval; ++i) {
        outcome.candidates.push_back(evaluate_and_refine_candidate(
            clusters[i],
            reference_pose,
            query_cones,
            candidate_landmarks,
            bounds,
            config,
            true,
            policy.max_verification_heading_diff
        ));
    }

    sort_refined_candidates(outcome.candidates);
    outcome.status = classify_candidates_and_reject_ambiguity(
        outcome.candidates,
        query_cones.size(),
        policy.thresholds,
        config
    );
    return outcome;
}

ConstellationSearchOutcome run_global_constellation_search(
    std::span<const QueryCone> query_cones,
    std::span<const mapping::GlobalLandmark> landmarks,
    uint64_t current_frame,
    const geometry::Pose2d& predicted_pose,
    const ConstellationSearchPolicy& policy,
    const LoopClosureConfig& config
) {
    ConstellationSearchOutcome outcome;
    const std::vector<HistoricalLandmark> all_landmarks = collect_all_confirmed_map_landmarks(
        landmarks,
        current_frame,
        config,
        policy.min_landmark_age_frames
    );
    outcome.map_landmarks_count = all_landmarks.size();
    if (all_landmarks.size() < config.min_constellation_landmarks) {
        return outcome;
    }

    const std::vector<RawPoseHypothesis> raw_hypotheses = generate_global_pair_hypotheses(
        query_cones,
        all_landmarks,
        config,
        policy.max_candidate_heading_diff
    );
    outcome.raw_hypotheses_count = raw_hypotheses.size();
    if (raw_hypotheses.empty()) {
        return outcome;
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
        score_pose_cluster(
            cl,
            query_cones,
            nearby,
            config,
            policy.max_verification_heading_diff
        );
    }
    sort_pose_clusters(clusters);

    outcome.clusters_count = clusters.size();
    const size_t max_eval =
        std::min(clusters.size(), std::max<size_t>(2, config.global_reloc_max_clusters));
    outcome.candidates.reserve(max_eval);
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
        outcome.candidates.push_back(evaluate_and_refine_candidate(
            clusters[i],
            predicted_pose,
            query_cones,
            nearby,
            default_bounds,
            config,
            false,
            policy.max_verification_heading_diff
        ));
    }

    sort_refined_candidates(outcome.candidates);
    outcome.status = classify_candidates_and_reject_ambiguity(
        outcome.candidates,
        query_cones.size(),
        policy.thresholds,
        config
    );
    return outcome;
}

std::optional<LoopClosureCandidate> verify_propagated_pose_candidate(
    const geometry::Pose2d& expected_pose,
    const geometry::Pose2d& predicted_pose,
    std::span<const QueryCone> query_cones,
    std::span<const mapping::GlobalLandmark> landmarks,
    uint64_t current_frame,
    const ConstellationSearchPolicy& policy,
    utils::Length temporal_trans_tol,
    utils::Angle temporal_yaw_tol,
    const LoopClosureConfig& config
) {
    const std::vector<HistoricalLandmark> all_landmarks = collect_all_confirmed_map_landmarks(
        landmarks,
        current_frame,
        config,
        policy.min_landmark_age_frames
    );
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
        false,
        policy.max_verification_heading_diff
    );

    const size_t den = std::max<size_t>(1, config.min_inlier_denominator);
    size_t effective_query_count = query_cones.size();
    if (policy.allow_open_frontier) {
        // On an open Lap-1 map frontier, only require the inlier ratio over query cones that
        // project near existing Confirmed landmarks so brand-new cones ahead of the map cannot
        // reject a tightly aligned VO-propagated match.
        const double frontier_radius_m =
            utils::siValue(config.verification_inlier_radius) + 2.5;
        const double frontier_radius_sq = frontier_radius_m * frontier_radius_m;
        const Eigen::Matrix2d rot = cand.candidate_pose.rotation_matrix();
        const Eigen::Vector2d trans_m = utils::siValue(cand.candidate_pose.translation);
        size_t mapped_query_count = 0;
        for (const QueryCone& qc : query_cones) {
            const Eigen::Vector2d pw = trans_m + rot * qc.local_pos_m;
            for (const HistoricalLandmark& hlm : nearby) {
                if ((pw - hlm.world_pos_m).squaredNorm() <= frontier_radius_sq) {
                    ++mapped_query_count;
                    break;
                }
            }
        }
        effective_query_count = std::max(cand.inlier_count, mapped_query_count);
    }
    const size_t min_req_inliers = std::max(
        policy.thresholds.min_verified_inliers,
        (effective_query_count * config.min_inlier_numerator + den - 1) / den
    );
    if (cand.inlier_count < min_req_inliers ||
        !cand.has_cross_track_diversity ||
        cand.spatial_spread < config.min_constellation_spread ||
        cand.lateral_span < config.min_lateral_span ||
        cand.rms_residual > policy.thresholds.max_verified_rms_residual) {
        return std::nullopt;
    }

    const utils::Length trans_err =
        utils::distance(cand.candidate_pose.translation, expected_pose.translation);
    const utils::Angle yaw_err = utils::abs(
        geometry::wrap_angle(cand.candidate_pose.yaw - expected_pose.yaw)
    );
    if (trans_err > temporal_trans_tol || yaw_err > temporal_yaw_tol) {
        return std::nullopt;
    }

    cand.accepted = true;
    cand.status = LoopClosureStatus::Verified;
    return cand;
}

geometry::WorldPoseCovariance3d estimate_se2_pose_covariance_from_correspondences(
    const geometry::Pose2d& world_from_vehicle,
    std::span<const VerifiedLandmarkCorrespondence> correspondences,
    std::span<const QueryCone> query_cones,
    std::span<const mapping::GlobalLandmark> landmarks,
    const LoopClosureConfig& config
) noexcept {
    constexpr double kDefaultPosVarM2 = 0.25;
    constexpr double kDefaultYawVarRad2 = 0.01;
    Eigen::Matrix3d fallback = Eigen::Matrix3d::Zero();
    fallback(0, 0) = kDefaultPosVarM2;
    fallback(1, 1) = kDefaultPosVarM2;
    fallback(2, 2) = kDefaultYawVarRad2;

    if (correspondences.size() < 2) {
        return geometry::WorldPoseCovariance3d{fallback};
    }

    const Eigen::Matrix2d rot = world_from_vehicle.rotation_matrix();
    Eigen::Matrix3d info = Eigen::Matrix3d::Zero();
    size_t used_count = 0;

    for (const VerifiedLandmarkCorrespondence& corr : correspondences) {
        Eigen::Matrix2d local_cov = config.kabsch_min_point_variance_m2 * Eigen::Matrix2d::Identity();
        for (const QueryCone& qc : query_cones) {
            if (qc.track_id == corr.track_id) {
                local_cov = qc.local_cov_m2;
                break;
            }
        }
        Eigen::Matrix2d world_lm_cov = config.kabsch_min_point_variance_m2 * Eigen::Matrix2d::Identity();
        for (const mapping::GlobalLandmark& lm : landmarks) {
            if (lm.id == corr.landmark_id) {
                world_lm_cov = utils::siValue(lm.marginal_covariance);
                break;
            }
        }

        Eigen::Matrix2d s_cov = world_lm_cov + rot * local_cov * rot.transpose();
        s_cov.diagonal().array() += config.correspondence_cov_diagonal_floor_m2;
        const Eigen::Matrix2d s_inv = geometry::invert_2x2_spd(s_cov);
        if (!s_inv.allFinite()) {
            continue;
        }

        const Eigen::Vector2d r_p = rot * utils::siValue(corr.local_position);
        Eigen::Matrix<double, 2, 3> jac;
        jac << 1.0, 0.0, -r_p.y(),
               0.0, 1.0,  r_p.x();
        info.noalias() += jac.transpose() * s_inv * jac;
        ++used_count;
    }

    if (used_count < 2) {
        return geometry::WorldPoseCovariance3d{fallback};
    }

    constexpr double kInfoReg = 1.0e-4;
    info.diagonal().array() += kInfoReg;
    const double det = info.determinant();
    if (!std::isfinite(det) || det <= 1.0e-12) {
        return geometry::WorldPoseCovariance3d{fallback};
    }

    Eigen::Matrix3d cov = info.inverse();
    if (!cov.allFinite()) {
        return geometry::WorldPoseCovariance3d{fallback};
    }
    cov = 0.5 * (cov + cov.transpose());
    return geometry::WorldPoseCovariance3d{cov};
}

void populate_accepted_closure_result(
    LoopClosureResult& result,
    const LoopClosureCandidate& accepted,
    uint64_t current_frame
) {
    result.status = LoopClosureStatus::Verified;
    result.diagnostics.status = LoopClosureStatus::Verified;
    result.aligned_odometry.current_pose = accepted.candidate_pose;
    result.allow_inter_pass_reobservation = true;
    result.in_mapped_corridor = true;
    result.closure_triggered_this_frame = true;
    result.accepted_candidate = accepted;
    result.active_correspondences = accepted.correspondences;

    uint64_t earliest_frame = current_frame;
    std::optional<utils::PoseId> earliest_pose_id{};
    for (const VerifiedLandmarkCorrespondence& c : accepted.correspondences) {
        if (c.landmark_created_frame < earliest_frame) {
            earliest_frame = c.landmark_created_frame;
            earliest_pose_id = c.landmark_created_pose_id;
        }
    }
    result.earliest_matched_pose_id = earliest_pose_id;
    result.earliest_matched_frame = earliest_frame;

    result.diagnostics.verified_inlier_count = accepted.inlier_count;
    result.diagnostics.pose_translation_correction =
        utils::norm(accepted.pose_correction.translation);
    result.diagnostics.pose_yaw_correction = utils::abs(accepted.pose_correction.yaw);
    result.diagnostics.verified_rms_residual = accepted.rms_residual;
}

} // namespace loop_closure

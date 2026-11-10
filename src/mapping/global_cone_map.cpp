#include "mapping/global_cone_map.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>
#include <utility>

#include <Eigen/Eigenvalues>
#include <Eigen/LU>

#include "tracking/hungarian.hpp"

namespace mapping {

namespace {

// Active current-frame cone observation paired with its world-frame projection.
struct ProjectedFrameObservation {
    utils::TrackId track_id{};
    tracking::TrackState track_state{tracking::TrackState::Tentative};
    uint32_t track_hits{1};
    LandmarkObservationRecord record{};
};

// Gated Mahalanobis distance and total assignment cost matrices between active landmarks and frame observations.
struct LandmarkAssociationMatrices {
    std::vector<size_t> active_landmark_indices{};
    Eigen::MatrixXd maha_matrix{};
    Eigen::MatrixXd cost_matrix{};
};

// Read-only classification of matched and ambiguous landmark/observation pairs prior to state updates.
struct LandmarkAssociationClassification {
    std::vector<std::optional<size_t>> obs_matched_active_idx{};
    std::vector<bool> obs_ambiguous{};
    std::vector<double> obs_mahalanobis{};
    std::vector<std::optional<utils::LandmarkId>> obs_competing_landmark_id{};
    std::vector<LandmarkStatus> obs_competing_landmark_status{};
};

// Inverts a 2x2 symmetric positive-definite matrix with a small diagonal regularization floor.
[[nodiscard]] Eigen::Matrix2d invert_2x2_spd(
    const Eigen::Matrix2d& mat,
    double min_diag = 1.0e-6
) noexcept {
    Eigen::Matrix2d reg = 0.5 * (mat + mat.transpose());
    reg(0, 0) = std::max(reg(0, 0), min_diag);
    reg(1, 1) = std::max(reg(1, 1), min_diag);

    const double det = reg(0, 0) * reg(1, 1) - reg(0, 1) * reg(1, 0);
    if (det <= 1.0e-12) {
        return (1.0 / min_diag) * Eigen::Matrix2d::Identity();
    }

    Eigen::Matrix2d inv;
    inv(0, 0) =  reg(1, 1) / det;
    inv(1, 1) =  reg(0, 0) / det;
    inv(0, 1) = -reg(0, 1) / det;
    inv(1, 0) = -reg(1, 0) / det;
    return inv;
}

// Enforces a cross-ray variance floor $\lambda_{\min} \ge \eta_{\text{cross}}\,\lambda_{\max}$ on a world
// observation covariance matrix so radial depth errors from earlier viewing angles do not cause false
// Mahalanobis rejections as the camera viewing ray rotates during approach and cornering.
[[nodiscard]] Eigen::Matrix2d condition_world_observation_covariance(
    const Eigen::Matrix2d& raw_cov,
    const GlobalMapConfig& config
) noexcept {
    const Eigen::Matrix2d sym = 0.5 * (raw_cov + raw_cov.transpose());
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> solver(sym);
    if (solver.info() != Eigen::Success) {
        return sym;
    }

    Eigen::Vector2d evals = solver.eigenvalues();
    const double cross_fraction = std::clamp(config.cross_ray_variance_fraction, 0.0, 1.0);
    evals(1) = std::max(evals(1), 1.0e-6);
    evals(0) = std::max({evals(0), cross_fraction * evals(1), 1.0e-6});

    const Eigen::Matrix2d& evecs = solver.eigenvectors();
    return (evecs * evals.asDiagonal() * evecs.transpose()).eval();
}

// Computes the conditioned world-frame observation information matrix $\Lambda_{\text{meas}} = \Sigma_{\text{cond},w}^{-1}$
// with bounded off-diagonal correlation so narrow-baseline ray intersections cannot extrapolate landmark positions.
[[nodiscard]] Eigen::Matrix2d compute_decoupled_observation_information(
    const Eigen::Matrix2d& raw_cov,
    const GlobalMapConfig& config
) noexcept {
    Eigen::Matrix2d cond_cov =
        condition_world_observation_covariance(raw_cov, config);
    const double corr_cap = std::clamp(config.max_observation_correlation, 0.0, 0.95);
    const double max_corr = corr_cap * std::sqrt(cond_cov(0, 0) * cond_cov(1, 1));
    cond_cov(0, 1) = std::clamp(cond_cov(0, 1), -max_corr, max_corr);
    cond_cov(1, 0) = cond_cov(0, 1);
    return invert_2x2_spd(cond_cov);
}

// Caps the eigenvalues of a 2x2 information matrix $\Lambda$ at $1 / \sigma_{\min}^2$ so repeated
// measurements with shared calibration errors cannot collapse marginal covariance to zero.
[[nodiscard]] Eigen::Matrix2d clamp_information_matrix(
    const Eigen::Matrix2d& info_mat,
    const GlobalMapConfig& config
) noexcept {
    const double min_sigma_m = std::max(
        1.0e-3,
        utils::siValue(config.min_landmark_positional_sigma)
    );
    const double max_info = 1.0 / (min_sigma_m * min_sigma_m);
    constexpr double min_info = 1.0e-4;

    const Eigen::Matrix2d sym = 0.5 * (info_mat + info_mat.transpose());
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> solver(sym);
    if (solver.info() != Eigen::Success) {
        return sym;
    }

    Eigen::Vector2d evals = solver.eigenvalues();
    evals(0) = std::clamp(evals(0), min_info, max_info);
    evals(1) = std::clamp(evals(1), min_info, max_info);
    const Eigen::Matrix2d& evecs = solver.eigenvectors();
    return (evecs * evals.asDiagonal() * evecs.transpose()).eval();
}

// Extracts a bounded world-frame $3 \times 3$ local pose covariance for measurement projection.
[[nodiscard]] Eigen::Matrix3d extract_bounded_local_pose_covariance(
    const odometry::OdometryResult& odometry,
    const GlobalMapConfig& config
) noexcept {
    Eigen::Matrix3d raw_cov = Eigen::Matrix3d::Zero();
    if (odometry.latest_registration.is_accepted()) {
        raw_cov = odometry.latest_registration.covariance;
    } else if (odometry.latest_node.has_value() &&
               !odometry.latest_node->relative_covariance.isZero(1.0e-12)) {
        raw_cov = odometry.latest_node->relative_covariance;
    } else {
        raw_cov = odometry.current_pose_covariance;
    }

    // Rotate the local vehicle-frame step covariance into the world frame via $R(\psi_w)$.
    const Eigen::Matrix2d r_w = odometry.current_pose.rotation_matrix();
    Eigen::Matrix3d world_cov = raw_cov;
    world_cov.topLeftCorner<2, 2>() =
        (r_w * raw_cov.topLeftCorner<2, 2>() * r_w.transpose()).eval();

    const double max_trans_var =
        utils::siValue(config.max_local_pose_trans_sigma) *
        utils::siValue(config.max_local_pose_trans_sigma);
    const double max_yaw_var =
        utils::siValue(config.max_local_pose_yaw_sigma) *
        utils::siValue(config.max_local_pose_yaw_sigma);

    world_cov(0, 0) = std::clamp(world_cov(0, 0), 0.0, max_trans_var);
    world_cov(1, 1) = std::clamp(world_cov(1, 1), 0.0, max_trans_var);
    world_cov(2, 2) = std::clamp(world_cov(2, 2), 0.0, max_yaw_var);
    const double max_off_diag = std::sqrt(world_cov(0, 0) * world_cov(1, 1));
    world_cov(0, 1) = std::clamp(world_cov(0, 1), -max_off_diag, max_off_diag);
    world_cov(1, 0) = world_cov(0, 1);
    world_cov(0, 2) = 0.0;
    world_cov(2, 0) = 0.0;
    world_cov(1, 2) = 0.0;
    world_cov(2, 1) = 0.0;

    return world_cov;
}

// Computes additive cost penalty for color compatibility between a landmark and observation,
// or std::nullopt when colors conflict with high confidence.
[[nodiscard]] std::optional<double> compute_landmark_color_penalty(
    const GlobalLandmark& landmark,
    const LocalConeObservation& obs,
    const GlobalMapConfig& config
) noexcept {
    if (landmark.color == perception::ConeColor::Unknown ||
        obs.color == perception::ConeColor::Unknown) {
        return config.unknown_color_penalty;
    }
    if (landmark.color == obs.color) {
        return 0.0;
    }
    if (perception::is_orange_family(landmark.color) &&
        perception::is_orange_family(obs.color)) {
        return config.orange_variant_penalty;
    }
    if (landmark.status == LandmarkStatus::Confirmed ||
        obs.confidence >= config.confident_color_threshold) {
        return std::nullopt;
    }
    return config.low_confidence_color_mismatch_penalty;
}

// Computes world-frame Mahalanobis distance between a persistent landmark and a projected observation:
// $$ S_{ij} = \Sigma_{\mathbf{m},i} + \Sigma_{\text{meas},w,j} + \sigma_{\text{drift}}^2 \Delta k\, I_2, \quad d_M = \sqrt{\mathbf{r}_w^\top S_{ij}^{-1} \mathbf{r}_w} $$
[[nodiscard]] std::optional<double> compute_world_mahalanobis_distance(
    const GlobalLandmark& landmark,
    const LandmarkObservationRecord& obs_rec,
    uint64_t current_frame,
    const GlobalMapConfig& config
) noexcept {
    const Eigen::Vector2d residual_m =
        utils::siValue(obs_rec.world_position) - utils::siValue(landmark.position);

    const uint64_t missed_gap = (current_frame > landmark.last_observed_frame + 1)
        ? std::min<uint64_t>(25, current_frame - landmark.last_observed_frame - 1)
        : 0;
    const double drift_sigma_m = utils::siValue(config.drift_sigma_per_missed_frame);
    const double drift_var_m2 =
        static_cast<double>(missed_gap) * drift_sigma_m * drift_sigma_m;

    const Eigen::Matrix2d obs_cov = condition_world_observation_covariance(
        utils::siValue(obs_rec.world_observation_covariance),
        config
    );
    Eigen::Matrix2d s_cov =
        utils::siValue(landmark.marginal_covariance) + obs_cov;
    s_cov.diagonal().array() += drift_var_m2;

    const double det = s_cov(0, 0) * s_cov(1, 1) - s_cov(0, 1) * s_cov(1, 0);
    if (det <= 1.0e-12) {
        return std::nullopt;
    }

    const Eigen::Matrix2d s_inv = invert_2x2_spd(s_cov);
    const double d2 = residual_m.transpose() * s_inv * residual_m;
    return std::sqrt(std::max(0.0, d2));
}

// Builds the gated Mahalanobis and assignment cost matrices between active landmarks and current observations.
[[nodiscard]] LandmarkAssociationMatrices build_landmark_association_matrices(
    const std::vector<GlobalLandmark>& landmarks,
    const std::vector<ProjectedFrameObservation>& frame_obs,
    uint64_t current_frame,
    const GlobalMapConfig& config
) {
    std::vector<size_t> active_indices;
    active_indices.reserve(landmarks.size());
    for (size_t i = 0; i < landmarks.size(); ++i) {
        if (landmarks[i].is_active()) {
            active_indices.push_back(i);
        }
    }

    std::unordered_set<utils::TrackId> current_frame_tracks;
    current_frame_tracks.reserve(frame_obs.size());
    for (const ProjectedFrameObservation& f_obs : frame_obs) {
        if (f_obs.track_id.is_valid()) {
            current_frame_tracks.insert(f_obs.track_id);
        }
    }

    constexpr double inf = std::numeric_limits<double>::infinity();
    const auto num_rows = static_cast<Eigen::Index>(active_indices.size());
    const auto num_cols = static_cast<Eigen::Index>(frame_obs.size());

    LandmarkAssociationMatrices mats{
        .active_landmark_indices = std::move(active_indices),
        .maha_matrix = Eigen::MatrixXd::Constant(num_rows, num_cols, inf),
        .cost_matrix = Eigen::MatrixXd::Constant(num_rows, num_cols, inf)
    };

    const double max_euclid_m = utils::siValue(config.max_association_distance);
    const double max_cont_euclid_m =
        utils::siValue(config.max_continuity_association_distance);
    for (size_t r = 0; r < mats.active_landmark_indices.size(); ++r) {
        const GlobalLandmark& lm = landmarks[mats.active_landmark_indices[r]];
        const double status_bias = (lm.status == LandmarkStatus::Confirmed)
            ? 0.0
            : config.tentative_landmark_cost_bias;

        const bool locked_to_active_track =
            lm.latest_track_id.has_value() &&
            current_frame_tracks.contains(*lm.latest_track_id) &&
            (current_frame <= lm.last_observed_frame + config.recent_track_lock_frames);

        for (size_t c = 0; c < frame_obs.size(); ++c) {
            const ProjectedFrameObservation& obs = frame_obs[c];

            // Anti-merge guard: if this landmark was just observed by a different track that is
            // simultaneously visible in the current frame, block hijacking by a second track.
            if (locked_to_active_track && obs.track_id != *lm.latest_track_id) {
                continue;
            }

            const bool is_same_recent_track =
                lm.latest_track_id.has_value() &&
                *lm.latest_track_id == obs.track_id &&
                (current_frame <= lm.last_observed_frame + config.recent_track_lock_frames);
            const double allowed_euclid_m = is_same_recent_track
                ? max_cont_euclid_m
                : max_euclid_m;
            const double allowed_maha = is_same_recent_track
                ? config.continuity_mahalanobis_gate
                : config.mahalanobis_gate;

            const std::optional<double> color_penalty = is_same_recent_track
                ? std::optional<double>(0.0)
                : compute_landmark_color_penalty(lm, obs.record.local_observation, config);
            if (!color_penalty.has_value()) {
                continue;
            }

            const double euclid_m =
                utils::siValue(utils::distance(lm.position, obs.record.world_position));
            if (euclid_m > allowed_euclid_m) {
                continue;
            }

            const std::optional<double> d_maha = compute_world_mahalanobis_distance(
                lm,
                obs.record,
                current_frame,
                config
            );
            if (!d_maha.has_value() || *d_maha > allowed_maha) {
                continue;
            }

            const double continuity_bonus = is_same_recent_track
                ? config.track_continuity_cost_bonus
                : 0.0;

            const auto r_idx = static_cast<Eigen::Index>(r);
            const auto c_idx = static_cast<Eigen::Index>(c);
            mats.maha_matrix(r_idx, c_idx) = *d_maha;
            mats.cost_matrix(r_idx, c_idx) = std::max(
                0.0,
                *d_maha + *color_penalty + status_bias - continuity_bonus
            );
        }
    }

    return mats;
}

// Classifies Hungarian assignments between active landmarks and frame observations, flagging ambiguous matches.
[[nodiscard]] LandmarkAssociationClassification classify_landmark_associations(
    const std::vector<GlobalLandmark>& landmarks,
    const LandmarkAssociationMatrices& mats,
    const std::vector<ProjectedFrameObservation>& frame_obs,
    const std::vector<tracking::AssignmentPair>& candidate_matches,
    const GlobalMapConfig& config
) {
    const size_t num_active = mats.active_landmark_indices.size();
    const size_t num_obs = frame_obs.size();

    LandmarkAssociationClassification result{
        .obs_matched_active_idx = std::vector<std::optional<size_t>>(num_obs, std::nullopt),
        .obs_ambiguous = std::vector<bool>(num_obs, false),
        .obs_mahalanobis = std::vector<double>(num_obs, 0.0),
        .obs_competing_landmark_id = std::vector<std::optional<utils::LandmarkId>>(num_obs, std::nullopt),
        .obs_competing_landmark_status = std::vector<LandmarkStatus>(num_obs, LandmarkStatus::Tentative)
    };

    constexpr double inf = std::numeric_limits<double>::infinity();
    std::vector<double> lm_assigned_maha(num_active, inf);
    std::vector<double> obs_assigned_maha(num_obs, inf);
    for (const tracking::AssignmentPair& pair : candidate_matches) {
        const double maha = mats.maha_matrix(
            static_cast<Eigen::Index>(pair.row),
            static_cast<Eigen::Index>(pair.col)
        );
        lm_assigned_maha[pair.row] = maha;
        obs_assigned_maha[pair.col] = maha;
    }

    struct EvaluatedMatch {
        tracking::AssignmentPair pair;
        double best_maha{0.0};
        std::vector<size_t> competing_obs{};
        bool is_ambiguous{false};
    };

    const double min_sep_m = utils::siValue(config.min_ambiguous_separation);
    std::vector<EvaluatedMatch> evaluated;
    evaluated.reserve(candidate_matches.size());

    // Pass 1: Check each candidate match for competing observations or competing landmarks.
    for (const tracking::AssignmentPair& pair : candidate_matches) {
        const size_t r = pair.row;
        const size_t c = pair.col;
        const GlobalLandmark& assigned_lm = landmarks[mats.active_landmark_indices[r]];
        const ProjectedFrameObservation& assigned_obs = frame_obs[c];
        const double best_maha = lm_assigned_maha[r];
        const double max_comp_maha =
            std::min(config.mahalanobis_gate, best_maha + config.ambiguous_mahalanobis_margin);

        const bool has_track_continuity =
            assigned_lm.latest_track_id.has_value() &&
            *assigned_lm.latest_track_id == assigned_obs.track_id;

        std::vector<size_t> comp_obs;
        if (!has_track_continuity) {
            for (size_t j = 0; j < num_obs; ++j) {
                if (j == c) {
                    continue;
                }
                const double alt_maha =
                    mats.maha_matrix(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(j));
                if (obs_assigned_maha[j] + config.ambiguous_mahalanobis_margin < alt_maha) {
                    continue;
                }
                if (alt_maha <= max_comp_maha) {
                    const double sep_m = utils::siValue(utils::distance(
                        frame_obs[j].record.world_position,
                        assigned_obs.record.world_position
                    ));
                    if (sep_m > min_sep_m) {
                        comp_obs.push_back(j);
                    }
                }
            }
        }

        bool has_competing_landmark = false;
        if (!has_track_continuity) {
            for (size_t i = 0; i < num_active; ++i) {
                if (i == r) {
                    continue;
                }
                const GlobalLandmark& alt_lm = landmarks[mats.active_landmark_indices[i]];
                if (assigned_lm.status == LandmarkStatus::Confirmed &&
                    alt_lm.status == LandmarkStatus::Tentative) {
                    continue;
                }
                const double alt_maha =
                    mats.maha_matrix(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(c));
                if (lm_assigned_maha[i] + config.ambiguous_mahalanobis_margin < alt_maha) {
                    continue;
                }
                if (alt_maha <= max_comp_maha) {
                    has_competing_landmark = true;
                    break;
                }
            }
        }

        evaluated.push_back(EvaluatedMatch{
            .pair = pair,
            .best_maha = best_maha,
            .competing_obs = std::move(comp_obs),
            .is_ambiguous = !comp_obs.empty() || has_competing_landmark
        });
    }

    // Pass 2: Commit unambiguous matches first.
    std::vector<std::optional<size_t>> lm_matched_obs(num_active, std::nullopt);
    for (const EvaluatedMatch& ev : evaluated) {
        if (ev.is_ambiguous) {
            continue;
        }
        result.obs_matched_active_idx[ev.pair.col] = ev.pair.row;
        result.obs_mahalanobis[ev.pair.col] = ev.best_maha;
        lm_matched_obs[ev.pair.row] = ev.pair.col;
    }

    // Pass 3: Mark rejected ambiguous pairs and their unmatched competing observations.
    for (const EvaluatedMatch& ev : evaluated) {
        if (!ev.is_ambiguous) {
            continue;
        }
        const GlobalLandmark& lm = landmarks[mats.active_landmark_indices[ev.pair.row]];
        auto mark_ambiguous = [&](size_t obs_idx, double maha_dist) {
            if (result.obs_matched_active_idx[obs_idx].has_value()) {
                return;
            }
            result.obs_ambiguous[obs_idx] = true;
            result.obs_mahalanobis[obs_idx] = maha_dist;
            result.obs_competing_landmark_id[obs_idx] = lm.id;
            result.obs_competing_landmark_status[obs_idx] = lm.status;
        };

        mark_ambiguous(ev.pair.col, ev.best_maha);
        for (size_t alt_c : ev.competing_obs) {
            const double alt_maha = mats.maha_matrix(
                static_cast<Eigen::Index>(ev.pair.row),
                static_cast<Eigen::Index>(alt_c)
            );
            mark_ambiguous(alt_c, alt_maha);
        }
    }

    // Pass 4: Prevent any remaining unmatched observation that fell inside an unmatched landmark's gate,
    // is too close to an already-matched landmark, or belongs to a TrackId that already owns an active landmark
    // from spawning a duplicate landmark.
    const double min_distinct_sep_m =
        utils::siValue(config.min_distinct_cone_separation);
    for (size_t c = 0; c < num_obs; ++c) {
        if (result.obs_matched_active_idx[c].has_value() || result.obs_ambiguous[c]) {
            continue;
        }
        for (size_t r = 0; r < num_active; ++r) {
            const GlobalLandmark& lm = landmarks[mats.active_landmark_indices[r]];
            const double d_maha =
                mats.maha_matrix(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c));
            const bool owns_same_recent_track =
                lm.latest_track_id.has_value() &&
                *lm.latest_track_id == frame_obs[c].track_id &&
                (frame_obs[c].record.frame_index <=
                 lm.last_observed_frame + config.recent_track_lock_frames);

            const double dist_to_lm_m = utils::siValue(
                utils::distance(lm.position, frame_obs[c].record.world_position)
            );
            const bool inside_unmatched_lm_gate =
                !lm_matched_obs[r].has_value() && d_maha <= config.mahalanobis_gate;
            const bool too_close_to_matched_lm =
                lm_matched_obs[r].has_value() && dist_to_lm_m < min_distinct_sep_m;

            if (owns_same_recent_track || inside_unmatched_lm_gate || too_close_to_matched_lm) {
                result.obs_ambiguous[c] = true;
                result.obs_mahalanobis[c] = std::isfinite(d_maha) ? d_maha : 0.0;
                result.obs_competing_landmark_id[c] = lm.id;
                result.obs_competing_landmark_status[c] = lm.status;
                break;
            }
        }
    }

    return result;
}

// Probabilistically fuses a new world-frame observation into an existing landmark using canonical information form
// with Huber robust downweighting for high-innovation measurements:
// $$ w_{\text{eff}} = w_{\text{indep}} \cdot \min\!\left(1,\; \frac{k_{\text{Huber}}}{d_M}\right), \quad \Lambda_i^+ = \text{clamp}\!\left(\Lambda_i + w_{\text{eff}} \Sigma_{\text{meas},w}^{-1}\right) $$
void fuse_observation_into_landmark(
    GlobalLandmark& landmark,
    const LandmarkObservationRecord& obs_rec,
    double mahalanobis_dist,
    const GlobalMapConfig& config,
    GlobalMapDiagnostics& diag
) {
    const Eigen::Vector2d z_w = utils::siValue(obs_rec.world_position);
    const Eigen::Matrix2d meas_cov_m2 =
        utils::siValue(obs_rec.world_observation_covariance);
    const Eigen::Matrix2d meas_info =
        compute_decoupled_observation_information(meas_cov_m2, config);

    const double raw_base_gain =
        (landmark.status == LandmarkStatus::Confirmed && landmark.observation_count >= 5)
            ? config.confirmed_observation_information_gain
            : config.repeated_observation_information_gain;
    const double base_gain = std::clamp(raw_base_gain, 0.02, 1.0);
    const double huber_weight =
        (mahalanobis_dist > config.huber_mahalanobis_threshold && mahalanobis_dist > 1.0e-6)
            ? (config.huber_mahalanobis_threshold / mahalanobis_dist)
            : 1.0;
    const double gain = base_gain * huber_weight;

    Eigen::Matrix2d effective_meas_info = meas_info;
    if (landmark.status == LandmarkStatus::Confirmed && landmark.observation_count >= 5) {
        const double max_conf_info =
            std::max(1.0, config.max_confirmed_observation_information);
        const double corr_cap = std::clamp(config.max_observation_correlation, 0.0, 0.95);
        effective_meas_info(0, 0) = std::min(effective_meas_info(0, 0), max_conf_info);
        effective_meas_info(1, 1) = std::min(effective_meas_info(1, 1), max_conf_info);
        const double max_off =
            corr_cap * std::sqrt(effective_meas_info(0, 0) * effective_meas_info(1, 1));
        effective_meas_info(0, 1) = std::clamp(effective_meas_info(0, 1), -max_off, max_off);
        effective_meas_info(1, 0) = effective_meas_info(0, 1);
    }

    const Eigen::Matrix2d raw_info =
        landmark.information_matrix + gain * effective_meas_info;
    const Eigen::Vector2d raw_eta =
        landmark.information_vector + gain * (effective_meas_info * z_w);
    const Eigen::Vector2d fused_pos_m = invert_2x2_spd(raw_info) * raw_eta;

    const Eigen::Matrix2d clamped_info = clamp_information_matrix(raw_info, config);
    const Eigen::Matrix2d marginal_cov_m2 = invert_2x2_spd(clamped_info);

    landmark.position = utils::pos2d(fused_pos_m);
    landmark.marginal_covariance = utils::cov2d(marginal_cov_m2);
    landmark.latest_observation_covariance = obs_rec.world_observation_covariance;
    landmark.information_matrix = clamped_info;
    landmark.information_vector = clamped_info * fused_pos_m;

    const double color_weight = std::max(
        config.min_color_evidence_weight,
        static_cast<double>(obs_rec.local_observation.confidence)
    );
    const perception::ColorEstimate color_est = perception::accumulate_color_evidence(
        landmark.color_evidence,
        landmark.color,
        obs_rec.local_observation.color,
        color_weight
    );
    landmark.color_evidence = color_est.evidence;
    landmark.color = color_est.dominant_color;

    landmark.observation_history.push_back(obs_rec);
    landmark.latest_track_id = obs_rec.track_id;
    landmark.last_observed_pose_id = obs_rec.pose_id;
    landmark.last_observed_frame = obs_rec.frame_index;
    ++landmark.observation_count;
    landmark.expected_in_fov_misses = 0;

    if (landmark.status == LandmarkStatus::Tentative &&
        landmark.observation_count >= config.min_observations_to_confirm &&
        marginal_cov_m2.trace() <= config.max_confirmation_variance_m2) {
        landmark.status = LandmarkStatus::Confirmed;
        ++diag.newly_confirmed_count;
    }
}

// Initializes a new Tentative (or immediately Confirmed if min_observations_to_confirm <= 1) GlobalLandmark.
[[nodiscard]] GlobalLandmark create_initial_landmark(
    utils::LandmarkId id,
    const LandmarkObservationRecord& obs_rec,
    const GlobalMapConfig& config
) {
    const Eigen::Vector2d z_w = utils::siValue(obs_rec.world_position);
    const Eigen::Matrix2d meas_cov_m2 =
        utils::siValue(obs_rec.world_observation_covariance);
    const Eigen::Matrix2d clamped_info = clamp_information_matrix(
        compute_decoupled_observation_information(meas_cov_m2, config),
        config
    );
    const Eigen::Matrix2d marginal_cov_m2 = invert_2x2_spd(clamped_info);

    const double color_weight = std::max(
        config.min_color_evidence_weight,
        static_cast<double>(obs_rec.local_observation.confidence)
    );
    const perception::ColorEstimate color_est = perception::accumulate_color_evidence(
        {0.0, 0.0, 0.0, 0.0},
        perception::ConeColor::Unknown,
        obs_rec.local_observation.color,
        color_weight
    );

    const LandmarkStatus initial_status =
        (config.min_observations_to_confirm <= 1 &&
         marginal_cov_m2.trace() <= config.max_confirmation_variance_m2)
            ? LandmarkStatus::Confirmed
            : LandmarkStatus::Tentative;

    return GlobalLandmark{
        .id = id,
        .status = initial_status,
        .position = obs_rec.world_position,
        .marginal_covariance = utils::cov2d(marginal_cov_m2),
        .latest_observation_covariance = obs_rec.world_observation_covariance,
        .information_matrix = clamped_info,
        .information_vector = clamped_info * z_w,
        .color = color_est.dominant_color,
        .color_evidence = color_est.evidence,
        .observation_history = {obs_rec},
        .latest_track_id = obs_rec.track_id,
        .created_pose_id = obs_rec.pose_id,
        .last_observed_pose_id = obs_rec.pose_id,
        .created_frame = obs_rec.frame_index,
        .last_observed_frame = obs_rec.frame_index,
        .observation_count = 1,
        .expected_in_fov_misses = 0
    };
}

// Marks unconfirmed Tentative landmarks as Rejected if they repeatedly fail to be observed inside
// the active camera FOV or exceed max_tentative_unseen_frames.
void reject_false_tentative_landmarks(
    std::vector<GlobalLandmark>& landmarks,
    const geometry::Pose2d& world_from_vehicle,
    uint64_t current_frame,
    const CameraCalibration& calibration,
    const GlobalMapConfig& config,
    GlobalMapDiagnostics& diag
) noexcept {
    for (GlobalLandmark& lm : landmarks) {
        if (lm.status != LandmarkStatus::Tentative ||
            lm.last_observed_frame == current_frame) {
            continue;
        }

        const utils::Position2d pos_veh =
            world_from_vehicle.inverse_transform_point(lm.position);
        const utils::Length range_m = utils::norm(pos_veh);
        const bool expected_in_fov =
            range_m <= config.expected_visibility_max_range &&
            is_within_camera_fov(
                pos_veh,
                calibration,
                config.expected_visibility_min_x,
                config.expected_visibility_fov_margin
            );

        if (expected_in_fov) {
            ++lm.expected_in_fov_misses;
        }

        const uint64_t unseen_frames = current_frame - lm.last_observed_frame;
        const double marginal_trace_m2 =
            utils::siValue(lm.marginal_covariance).trace();
        if (!expected_in_fov &&
            lm.expected_in_fov_misses < config.max_tentative_in_fov_misses &&
            lm.observation_count >= config.min_observations_to_confirm_on_fov_exit &&
            marginal_trace_m2 <= config.max_fov_exit_confirmation_variance_m2 &&
            unseen_frames >= 3) {
            lm.status = LandmarkStatus::Confirmed;
            ++diag.newly_confirmed_count;
            continue;
        }

        if (lm.expected_in_fov_misses >= config.max_tentative_in_fov_misses ||
            unseen_frames > config.max_tentative_unseen_frames) {
            lm.status = LandmarkStatus::Rejected;
            ++diag.newly_rejected_count;
        }
    }
}

// Returns true if two landmarks have ever been observed in the same video frame, meaning they
// were simultaneously visible as two distinct cones and must never be merged.
[[nodiscard]] bool have_overlapping_observation_frames(
    const GlobalLandmark& a,
    const GlobalLandmark& b
) noexcept {
    for (const LandmarkObservationRecord& rec_a : a.observation_history) {
        for (const LandmarkObservationRecord& rec_b : b.observation_history) {
            if (rec_a.frame_index == rec_b.frame_index) {
                return true;
            }
        }
    }
    return false;
}

// Returns true if two landmarks have compatible colors for duplicate resolution.
[[nodiscard]] bool have_compatible_landmark_colors(
    const GlobalLandmark& a,
    const GlobalLandmark& b
) noexcept {
    if (a.color == perception::ConeColor::Unknown ||
        b.color == perception::ConeColor::Unknown ||
        a.color == b.color) {
        return true;
    }
    return perception::is_orange_family(a.color) &&
           perception::is_orange_family(b.color);
}

// Safely merges a redundant disjoint-frame duplicate landmark into a primary landmark and marks the duplicate Rejected.
void merge_duplicate_into_primary(
    GlobalLandmark& primary,
    GlobalLandmark& duplicate,
    const GlobalMapConfig& config,
    GlobalMapDiagnostics& diag
) {
    const bool was_tentative = (primary.status == LandmarkStatus::Tentative);

    const Eigen::Matrix2d raw_info =
        primary.information_matrix +
        config.repeated_observation_information_gain * duplicate.information_matrix;
    const Eigen::Vector2d raw_eta =
        primary.information_vector +
        config.repeated_observation_information_gain * duplicate.information_vector;
    const Eigen::Vector2d fused_pos_m = invert_2x2_spd(raw_info) * raw_eta;

    const Eigen::Matrix2d clamped_info = clamp_information_matrix(raw_info, config);
    const Eigen::Matrix2d marginal_cov_m2 = invert_2x2_spd(clamped_info);
    primary.position = utils::pos2d(fused_pos_m);
    primary.marginal_covariance = utils::cov2d(marginal_cov_m2);
    primary.information_matrix = clamped_info;
    primary.information_vector = clamped_info * fused_pos_m;

    for (size_t k = 0; k < primary.color_evidence.size(); ++k) {
        primary.color_evidence[k] += duplicate.color_evidence[k];
    }
    const auto best_it = std::ranges::max_element(primary.color_evidence);
    if (*best_it > 0.0) {
        primary.color = static_cast<perception::ConeColor>(
            std::distance(primary.color_evidence.begin(), best_it)
        );
    }

    primary.observation_history.insert(
        primary.observation_history.end(),
        duplicate.observation_history.begin(),
        duplicate.observation_history.end()
    );
    std::ranges::sort(
        primary.observation_history,
        [](const LandmarkObservationRecord& lhs, const LandmarkObservationRecord& rhs) {
            return lhs.frame_index < rhs.frame_index;
        }
    );

    primary.observation_count =
        static_cast<uint32_t>(primary.observation_history.size());
    if (duplicate.last_observed_frame >= primary.last_observed_frame) {
        primary.last_observed_frame = duplicate.last_observed_frame;
        primary.last_observed_pose_id = duplicate.last_observed_pose_id;
        primary.latest_track_id = duplicate.latest_track_id;
        primary.latest_observation_covariance = duplicate.latest_observation_covariance;
    }

    if (primary.status == LandmarkStatus::Tentative &&
        primary.observation_count >= config.min_observations_to_confirm &&
        marginal_cov_m2.trace() <= config.max_confirmation_variance_m2) {
        primary.status = LandmarkStatus::Confirmed;
        if (was_tentative) {
            ++diag.newly_confirmed_count;
        }
    }

    duplicate.status = LandmarkStatus::Rejected;
    ++diag.newly_rejected_count;
    ++diag.deduplicated_count;
}

// Detects and resolves disjoint-frame duplicate landmarks that have converged to the same physical cone.
void deduplicate_converged_landmarks(
    std::vector<GlobalLandmark>& landmarks,
    const GlobalMapConfig& config,
    GlobalMapDiagnostics& diag
) {
    const double max_dup_dist_m = utils::siValue(config.duplicate_merge_max_distance);

    for (size_t i = 0; i < landmarks.size(); ++i) {
        if (!landmarks[i].is_active()) {
            continue;
        }
        for (size_t j = i + 1; j < landmarks.size(); ++j) {
            if (!landmarks[j].is_active()) {
                continue;
            }
            if (!have_compatible_landmark_colors(landmarks[i], landmarks[j])) {
                continue;
            }
            if (have_overlapping_observation_frames(landmarks[i], landmarks[j])) {
                continue;
            }

            const double dist_m =
                utils::siValue(utils::distance(landmarks[i].position, landmarks[j].position));
            if (dist_m > max_dup_dist_m) {
                continue;
            }

            const Eigen::Vector2d diff_m =
                utils::siValue(landmarks[i].position) - utils::siValue(landmarks[j].position);
            const Eigen::Matrix2d combined_cov =
                utils::siValue(landmarks[i].marginal_covariance) +
                utils::siValue(landmarks[j].marginal_covariance);
            const double d_maha = std::sqrt(
                std::max(0.0, (diff_m.transpose() * invert_2x2_spd(combined_cov) * diff_m)(0, 0))
            );
            if (d_maha > config.duplicate_merge_mahalanobis_gate) {
                continue;
            }

            // Prefer keeping Confirmed over Tentative, or the landmark with more observations.
            const bool keep_i =
                (landmarks[i].status == LandmarkStatus::Confirmed &&
                 landmarks[j].status != LandmarkStatus::Confirmed) ||
                (landmarks[i].status == landmarks[j].status &&
                 landmarks[i].observation_count >= landmarks[j].observation_count);

            if (keep_i) {
                merge_duplicate_into_primary(landmarks[i], landmarks[j], config, diag);
            } else {
                merge_duplicate_into_primary(landmarks[j], landmarks[i], config, diag);
                break;
            }
        }
    }
}

// Tallies final status counts and active world coordinate bounds across all stored landmarks.
void finalize_diagnostics_and_bounds(
    const std::vector<GlobalLandmark>& landmarks,
    GlobalMapDiagnostics& diag,
    utils::Position2d& map_min,
    utils::Position2d& map_max
) noexcept {
    bool bounds_initialized = false;
    double min_x = 0.0;
    double max_x = 0.0;
    double min_y = 0.0;
    double max_y = 0.0;

    for (const GlobalLandmark& lm : landmarks) {
        if (lm.status == LandmarkStatus::Confirmed) {
            ++diag.confirmed_landmarks;
        } else if (lm.status == LandmarkStatus::Tentative) {
            ++diag.tentative_landmarks;
        } else {
            ++diag.rejected_landmarks;
        }

        if (lm.is_active()) {
            const double x = utils::siValue(utils::x(lm.position));
            const double y = utils::siValue(utils::y(lm.position));
            if (!bounds_initialized) {
                min_x = x;
                max_x = x;
                min_y = y;
                max_y = y;
                bounds_initialized = true;
            } else {
                min_x = std::min(min_x, x);
                max_x = std::max(max_x, x);
                min_y = std::min(min_y, y);
                max_y = std::max(max_y, y);
            }
        }
    }

    map_min = utils::pos2d(min_x, min_y);
    map_max = utils::pos2d(max_x, max_y);
}

} // namespace

const char* landmark_status_to_label(LandmarkStatus status) noexcept {
    switch (status) {
        case LandmarkStatus::Tentative:
            return "TENT";
        case LandmarkStatus::Confirmed:
            return "CONF";
        case LandmarkStatus::Rejected:
            return "REJ";
    }
    return "TENT";
}

const char* landmark_association_outcome_to_label(
    LandmarkAssociationOutcome outcome
) noexcept {
    switch (outcome) {
        case LandmarkAssociationOutcome::MatchedExisting:
            return "MATCH";
        case LandmarkAssociationOutcome::InitializedNew:
            return "NEW";
        case LandmarkAssociationOutcome::AmbiguousRejected:
            return "AMB";
        case LandmarkAssociationOutcome::OutOfInitializationRange:
            return "OUT_OF_RANGE";
        case LandmarkAssociationOutcome::UnobservablePoseSkipped:
            return "UNOBSERVABLE_POSE";
    }
    return "NEW";
}

LandmarkObservationRecord project_observation_to_world(
    const LocalConeObservation& local_obs,
    utils::TrackId track_id,
    utils::PoseId pose_id,
    uint64_t frame_index,
    const geometry::Pose2d& world_from_vehicle,
    const Eigen::Matrix3d& local_pose_covariance,
    utils::Length cone_base_sigma_floor
) noexcept {
    const double base_floor_m = utils::siValue(cone_base_sigma_floor);
    Eigen::Matrix2d local_cov_m2 = utils::siValue(local_obs.covariance);
    local_cov_m2.diagonal().array() += base_floor_m * base_floor_m;

    const utils::Position2d world_pos =
        world_from_vehicle.transform_point(local_obs.position);
    const utils::Covariance2d world_cov = geometry::propagate_point_covariance(
        world_from_vehicle,
        local_pose_covariance,
        local_obs.position,
        utils::cov2d(local_cov_m2)
    );

    return LandmarkObservationRecord{
        .pose_id = pose_id,
        .frame_index = frame_index,
        .track_id = track_id,
        .detection_id = local_obs.detection_id,
        .local_observation = local_obs,
        .world_position = world_pos,
        .world_observation_covariance = world_cov
    };
}

GlobalConeMap::GlobalConeMap(
    const CameraCalibration& calibration,
    const GlobalMapConfig& config
)
    : calibration(calibration),
      config(config) {}

void GlobalConeMap::reset() noexcept {
    this->stored_landmarks.clear();
}

GlobalMapResult GlobalConeMap::update(
    const std::vector<tracking::ConeTrack>& tracks,
    const odometry::OdometryResult& odometry
) {
    const uint64_t current_frame = odometry.frame_index;
    GlobalMapDiagnostics diag;
    diag.frame_index = current_frame;

    const bool pose_valid_for_mapping =
        this->calibration.has_observable_metric_scale() &&
        odometry.estimator_state != odometry::EstimatorState::Lost &&
        (odometry.pose_observable ||
         current_frame == 1 ||
         odometry.estimator_state == odometry::EstimatorState::Degraded);

    const bool can_initialize_new_landmarks =
        this->calibration.has_observable_metric_scale() &&
        odometry.estimator_state != odometry::EstimatorState::Lost &&
        (odometry.pose_observable || current_frame == 1);

    const utils::PoseId current_pose_id = odometry.latest_node.has_value()
        ? odometry.latest_node->pose_id
        : utils::PoseId{current_frame};
    const Eigen::Matrix3d local_pose_cov =
        extract_bounded_local_pose_covariance(odometry, this->config);

    // 1. Collect current-frame matched track observations and project them into the world frame.
    std::vector<ProjectedFrameObservation> frame_obs;
    frame_obs.reserve(tracks.size());

    for (const tracking::ConeTrack& track : tracks) {
        if (track.missed_frames > 0 || !track.matched_detection_id.has_value()) {
            continue;
        }
        LocalConeObservation local_obs = track.latest_observation;
        if (local_obs.color == perception::ConeColor::Unknown &&
            track.color != perception::ConeColor::Unknown) {
            local_obs.color = track.color;
        }

        frame_obs.push_back(ProjectedFrameObservation{
            .track_id = track.id,
            .track_state = track.state,
            .track_hits = track.total_hits,
            .record = project_observation_to_world(
                local_obs,
                track.id,
                current_pose_id,
                current_frame,
                odometry.current_pose,
                local_pose_cov,
                this->config.cone_base_sigma_floor
            )
        });
    }

    std::vector<FrameLandmarkAssociation> associations;
    associations.reserve(frame_obs.size());

    if (!pose_valid_for_mapping) {
        for (const ProjectedFrameObservation& obs : frame_obs) {
            associations.push_back(FrameLandmarkAssociation{
                .track_id = obs.track_id,
                .detection_id = obs.record.detection_id,
                .landmark_id = std::nullopt,
                .landmark_status = LandmarkStatus::Tentative,
                .outcome = LandmarkAssociationOutcome::UnobservablePoseSkipped,
                .world_observation_position = obs.record.world_position,
                .world_observation_covariance = obs.record.world_observation_covariance,
                .mahalanobis_distance = 0.0
            });
        }

        utils::Position2d map_min{utils::pos2d(0.0, 0.0)};
        utils::Position2d map_max{utils::pos2d(0.0, 0.0)};
        finalize_diagnostics_and_bounds(this->stored_landmarks, diag, map_min, map_max);
        return GlobalMapResult{
            .landmarks = this->stored_landmarks,
            .associations = std::move(associations),
            .diagnostics = diag,
            .map_min = map_min,
            .map_max = map_max
        };
    }

    // 2. Build world-frame association matrices and solve global 1-to-1 bipartite matching.
    const LandmarkAssociationMatrices matrices = build_landmark_association_matrices(
        this->stored_landmarks,
        frame_obs,
        current_frame,
        this->config
    );
    const double max_valid_cost =
        this->config.continuity_mahalanobis_gate +
        this->config.low_confidence_color_mismatch_penalty +
        this->config.tentative_landmark_cost_bias;
    const std::vector<tracking::AssignmentPair> candidate_matches =
        tracking::solve_hungarian(matrices.cost_matrix, max_valid_cost);

    // 3. Classify candidate matches into unambiguous associations vs. ambiguity rejections.
    const LandmarkAssociationClassification classification =
        classify_landmark_associations(
            this->stored_landmarks,
            matrices,
            frame_obs,
            candidate_matches,
            this->config
        );

    // 4. Fuse unambiguous matches and initialize new Tentative landmarks for valid unmatched observations.
    const double max_init_range_m = utils::siValue(this->config.max_initialization_range);

    for (size_t c = 0; c < frame_obs.size(); ++c) {
        const ProjectedFrameObservation& obs = frame_obs[c];

        if (const std::optional<size_t> active_idx = classification.obs_matched_active_idx[c]) {
            const size_t lm_idx = matrices.active_landmark_indices[*active_idx];
            GlobalLandmark& lm = this->stored_landmarks[lm_idx];

            fuse_observation_into_landmark(
                lm,
                obs.record,
                classification.obs_mahalanobis[c],
                this->config,
                diag
            );
            ++diag.matched_count;

            associations.push_back(FrameLandmarkAssociation{
                .track_id = obs.track_id,
                .detection_id = obs.record.detection_id,
                .landmark_id = lm.id,
                .landmark_status = lm.status,
                .outcome = LandmarkAssociationOutcome::MatchedExisting,
                .world_observation_position = obs.record.world_position,
                .world_observation_covariance = obs.record.world_observation_covariance,
                .mahalanobis_distance = classification.obs_mahalanobis[c]
            });
            continue;
        }

        if (classification.obs_ambiguous[c]) {
            ++diag.ambiguous_count;
            associations.push_back(FrameLandmarkAssociation{
                .track_id = obs.track_id,
                .detection_id = obs.record.detection_id,
                .landmark_id = classification.obs_competing_landmark_id[c],
                .landmark_status = classification.obs_competing_landmark_status[c],
                .outcome = LandmarkAssociationOutcome::AmbiguousRejected,
                .world_observation_position = obs.record.world_position,
                .world_observation_covariance = obs.record.world_observation_covariance,
                .mahalanobis_distance = classification.obs_mahalanobis[c]
            });
            continue;
        }

        const double local_range_m =
            utils::siValue(utils::norm(obs.record.local_observation.position));
        const double local_var_trace_m2 =
            utils::siValue(obs.record.local_observation.covariance).trace();
        const bool track_ready_for_init =
            (obs.track_hits >= this->config.min_track_hits_to_initialize) ||
            (obs.track_state == tracking::TrackState::Confirmed) ||
            (this->config.min_observations_to_confirm <= 1);

        if (!can_initialize_new_landmarks ||
            !track_ready_for_init ||
            local_range_m > max_init_range_m ||
            local_var_trace_m2 > this->config.max_initialization_variance_m2) {
            associations.push_back(FrameLandmarkAssociation{
                .track_id = obs.track_id,
                .detection_id = obs.record.detection_id,
                .landmark_id = std::nullopt,
                .landmark_status = LandmarkStatus::Tentative,
                .outcome = can_initialize_new_landmarks
                    ? LandmarkAssociationOutcome::OutOfInitializationRange
                    : LandmarkAssociationOutcome::UnobservablePoseSkipped,
                .world_observation_position = obs.record.world_position,
                .world_observation_covariance = obs.record.world_observation_covariance,
                .mahalanobis_distance = 0.0
            });
            continue;
        }

        const utils::LandmarkId new_id{this->next_landmark_id++};
        GlobalLandmark new_lm = create_initial_landmark(new_id, obs.record, this->config);
        const LandmarkStatus initial_status = new_lm.status;
        if (initial_status == LandmarkStatus::Confirmed) {
            ++diag.newly_confirmed_count;
        }
        this->stored_landmarks.push_back(std::move(new_lm));
        ++diag.new_landmarks_count;

        associations.push_back(FrameLandmarkAssociation{
            .track_id = obs.track_id,
            .detection_id = obs.record.detection_id,
            .landmark_id = new_id,
            .landmark_status = initial_status,
            .outcome = LandmarkAssociationOutcome::InitializedNew,
            .world_observation_position = obs.record.world_position,
            .world_observation_covariance = obs.record.world_observation_covariance,
            .mahalanobis_distance = 0.0
        });
    }

    // 5. Reject unconfirmed Tentative landmarks that are repeatedly missed inside the active camera FOV,
    // and safely deduplicate disjoint-frame landmarks that have converged onto the same physical cone.
    if (can_initialize_new_landmarks) {
        reject_false_tentative_landmarks(
            this->stored_landmarks,
            odometry.current_pose,
            current_frame,
            this->calibration,
            this->config,
            diag
        );
        deduplicate_converged_landmarks(
            this->stored_landmarks,
            this->config,
            diag
        );
    }

    utils::Position2d map_min{utils::pos2d(0.0, 0.0)};
    utils::Position2d map_max{utils::pos2d(0.0, 0.0)};
    finalize_diagnostics_and_bounds(this->stored_landmarks, diag, map_min, map_max);

    return GlobalMapResult{
        .landmarks = this->stored_landmarks,
        .associations = std::move(associations),
        .diagnostics = diag,
        .map_min = map_min,
        .map_max = map_max
    };
}

} // namespace mapping

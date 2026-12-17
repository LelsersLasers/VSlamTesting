#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "camera/camera_calibration.hpp"
#include "loop_closure/loop_closer.hpp"
#include "odometry/monocular_odometry.hpp"
#include "perception/roi_mask.hpp"
#include "utils/quantities.hpp"

namespace mapping {

struct GlobalLandmark;
struct GlobalMapConfig;
struct GlobalMapDiagnostics;

// Clamped Bayesian log-odds existence and 3D projective negative-observability parameters
// governing landmark confirmation, same-pass false-positive suppression, and localized
// cross-lap pruning of stray or displaced cones.
struct LandmarkExistenceConfig {
    // Prior log-odds $L_0 = \ln \frac{P_0}{1 - P_0}$ before the first observation (-1.20 => P_0 = 23.1%).
    double prior_log_odds{-1.20};

    // Positive log-likelihood ratio $\Delta L_{\text{hit}} = \ln \frac{p_{\text{det}}}{p_{\text{fp}}}$ per match.
    double hit_log_odds{1.60};

    // Negative log-likelihood magnitude $\Delta L_{\text{miss}} = \left|\ln \frac{1 - p_{\text{det}}}{1 - p_{\text{fp}}}\right|$
    // per verified unmasked, unoccluded close-range miss.
    double miss_log_odds{0.75};

    // Upper saturation clamp $L_{\max}$ (+6.00 => P = 99.75%) keeping heavily observed Lap-1 landmarks
    // prunable (~10 verified close-range misses) if absent on localized subsequent laps.
    double max_log_odds{6.00};

    // Lower clamp $L_{\min}$ (-3.00 => P = 4.7%).
    double min_log_odds{-3.00};

    // Log-odds cap for landmarks observed exclusively beyond far_only_min_range until corroborated up close
    // (+2.25 => ~5 verified close-range misses to prune an uncorroborated far-field ghost).
    double far_only_max_log_odds{2.25};

    // Confirmation log-odds floor $L_{\text{confirm}}$ (0.0 => P >= 50% positive net odds) required
    // alongside min_observations_to_confirm and max_confirmation_variance to promote Tentative -> Confirmed.
    double confirm_log_odds{0.0};

    // Rejection threshold $L_{\text{reject}}$ at or below which an active landmark becomes Rejected.
    double reject_log_odds{-1.50};

    // Consecutive expected-FOV miss limit and unseen-frame expiry window for unconfirmed Tentative candidates.
    uint32_t max_tentative_consecutive_misses{3};
    uint64_t max_tentative_unseen_frames{24};

    // Observations within the current visit (including >= min_close_observations_to_certify_pass
    // close observations <= close_corroboration_max_range) required to certify that the landmark
    // was physically corroborated up close on this pass, preventing close sensor-exit blind-spot
    // erosion while resetting to 0 on every subsequent lap/revisit. Uncorroborated same-pass
    // landmarks (>= min_observations_to_certify_pass) are also shielded from detector-threshold
    // flicker until the vehicle approaches at least same_pass_refutation_approach_margin closer
    // than min_observed_range.
    utils::Length close_corroboration_max_range{utils::length(6.5)};
    uint32_t min_close_observations_to_certify_pass{1};
    uint32_t min_observations_to_certify_pass{5};
    utils::Length same_pass_refutation_approach_margin{utils::length(0.35)};

    // Curvature-consistent cross-lap heading allowance $\Delta\psi_{\text{reobs}} + \kappa_{\max}\max(0, r_{\text{ref}} - r)$
    // (clamped to max_approach_yaw_difference < 90 deg) when a landmark only has pre-corner Pass-1 observations
    // at range $r_{\text{ref}} > r$, preserving opposite-lane immunity while refuting corner-entry ghosts.
    utils::Curvature max_approach_curvature{utils::curvature(0.18)};
    utils::Angle max_approach_yaw_difference{utils::degAngle(75.0)};

    // Minimum active current-frame inter-pass landmark correspondences and maximum alignment RMS
    // residual required before applying cross-lap negative observability decay to Confirmed landmarks.
    size_t min_inter_pass_matches_for_pruning{3};
    utils::Length max_pruning_closure_rms_residual{utils::length(0.45)};

    // Unexplained-detection exclusion neighborhood around a Confirmed landmark's projected local
    // position (inflated by bounded pose translation & yaw uncertainty) protecting real cones when
    // pose slip causes a valid detection to miss the strict association gate.
    utils::Length unexplained_detection_radius{utils::length(1.35)};
    double unexplained_pose_sigma_scale{2.0};

    // Camera frustum, range, and ROI pixel margin gates for negative-information verification.
    utils::Length min_visibility_x{utils::length(1.5)};
    utils::Length tentative_max_visibility_range{utils::length(14.0)};
    utils::Length confirmed_verification_min_range{utils::length(3.5)};
    utils::Length confirmed_verification_max_range{utils::length(9.2)};
    utils::Angle visibility_fov_margin{utils::degAngle(-4.0)};
    int32_t roi_border_margin_px{6};

    // 3D cone-on-cone image-space occlusion & NMS shadow margin cast by closer detected cones.
    utils::Length occlusion_min_depth_gap{utils::length(0.40)};
    double occlusion_width_padding_ratio{0.30};
    double occlusion_height_padding_ratio{0.20};
    double occlusion_min_padding_px{3.0};

    // Physical swept ego-chassis corridor directly ahead of the nosecone mask where no standing cone
    // can physically remain as the vehicle drives through (already-corroborated pass cones are exempt).
    utils::Length chassis_footprint_min_x{utils::length(-0.50)};
    utils::Length chassis_footprint_max_x{utils::length(6.50)};
    utils::Length chassis_footprint_half_width{utils::length(1.25)};

    // Pass-by hygiene for depth-unverified far-only landmarks (min_observed_range > far_only_min_range)
    // that pass abeam of the vehicle without ever obtaining a close-range corroborating observation.
    utils::Length far_only_min_range{utils::length(9.5)};
    uint32_t far_only_well_supported_min_obs{5};
    utils::Length far_only_wide_pass_lat_limit{utils::length(12.0)};
    utils::Length far_only_tight_pass_lat_limit{utils::length(6.5)};
    utils::Length far_only_pass_x_threshold{utils::length(1.0)};
};

// Per-frame sensor, localization, and association context for negative landmark observability evaluation.
struct LandmarkExistenceFrameContext {
    uint64_t current_frame{0};
    const odometry::OdometryResult& aligned_odometry;
    const loop_closure::LoopClosureResult& loop_closure;
    const camera::CameraCalibration& calibration;
    const perception::RoiMask* roi_mask{nullptr};
    std::span<const camera::LocalConeObservation> detected_local_cones{};
    std::span<const camera::LocalConeObservation> unmatched_local_cones{};
    std::span<const uint8_t> exempt_landmark_mask{};
};

// Returns the confirmation log-odds threshold $L_{\text{confirm}}$ calibrated to min_observations_to_confirm.
[[nodiscard]] double confirmation_log_odds_threshold(
    const GlobalMapConfig& config
) noexcept;

// Computes initial clamped existence log-odds $L_1$ for a newly initialized landmark observed at local_obs_range.
[[nodiscard]] double initial_landmark_existence_log_odds(
    utils::Length local_obs_range,
    const GlobalMapConfig& config
) noexcept;

// Returns true if a Tentative landmark meets observation count, Bayesian existence log-odds, and local variance criteria.
[[nodiscard]] bool meets_landmark_confirmation_criteria(
    const GlobalLandmark& landmark,
    double covariance_trace_m2,
    const GlobalMapConfig& config
) noexcept;

// Applies a positive Bayesian existence update upon matching an observation at local_obs_range.
void record_landmark_existence_hit(
    GlobalLandmark& landmark,
    utils::Length local_obs_range,
    bool starts_new_visit,
    const GlobalMapConfig& config
) noexcept;

// Combines net Bayesian existence evidence above the prior when merging a duplicate landmark into primary.
void merge_landmark_existence_evidence(
    GlobalLandmark& primary,
    const GlobalLandmark& duplicate,
    const GlobalMapConfig& config
) noexcept;

// Transitions an active landmark to LandmarkStatus::Rejected, releasing its observation history and updating diagnostics.
void mark_landmark_rejected(
    GlobalLandmark& landmark,
    GlobalMapDiagnostics& diag,
    bool count_as_existence_prune = false
) noexcept;

// Returns true when active inter-pass correspondences provide a full-DOF SE(2) pose lock
// (sufficient match count, non-degenerate Kabsch spatial spread for yaw observability, and
// bounded world-frame RMS alignment residual).
[[nodiscard]] bool has_observable_inter_pass_se2_lock(
    const loop_closure::LoopClosureResult& loop_closure,
    const geometry::Pose2d& world_from_vehicle,
    size_t min_correspondences,
    double min_spread_sq_m2,
    utils::Length max_rms_residual
) noexcept;

// Evaluates negative camera/ROI/occlusion observability and Bayesian existence decay across all active landmarks,
// pruning unconfirmed false positives as well as stray or displaced Confirmed landmarks on verified revisits.
void update_negative_landmark_existence(
    std::vector<GlobalLandmark>& landmarks,
    const LandmarkExistenceFrameContext& ctx,
    const GlobalMapConfig& config,
    GlobalMapDiagnostics& diag
) noexcept;

} // namespace mapping

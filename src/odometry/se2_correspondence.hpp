#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "camera/camera_calibration.hpp"
#include "tracking/cone_tracker.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace odometry {

// Filtering and weighting parameters for consecutive-frame track correspondences.
struct CorrespondenceFilterConfig {
    utils::Length max_registration_range{utils::length(28.0)};
    double tentative_track_weight{0.65};
    uint32_t min_track_consecutive_hits{2};
};

// Matched local cone observation pair across consecutive frames $k-1$ and $k$.
struct ConeCorrespondence {
    utils::TrackId track_id{};
    tracking::TrackState track_state{tracking::TrackState::Tentative};
    camera::LocalConeObservation prev_observation{};
    camera::LocalConeObservation curr_observation{};
    // Heuristic precision priority used to rank top correspondences for 2-point consensus hypothesis generation.
    double consensus_priority{1.0};
};

// Result of extracting and pre-filtering consecutive-frame correspondences from active tracks.
struct ExtractedCorrespondences {
    std::vector<ConeCorrespondence> correspondences{};
    size_t near_horizon_rejected_count{0};
};

// Decoupled vehicle-frame longitudinal and lateral measurement variances $(\sigma_{x,i}^2, \sigma_{y,i}^2)$:
// $$ \sigma_{x,i}^2 = \Sigma_{p,i}(0,0) + \Sigma_{q,i}(0,0) + \sigma_{x,\text{floor}}^2 $$
// $$ \sigma_{y,i}^2 = \sigma_{y\mid x,p}^2 + \sigma_{y\mid x,q}^2 + \alpha_{\text{rad}}\bigl(\sigma_{\text{rad},y,p}^2 + \sigma_{\text{rad},y,q}^2\bigr) + \sigma_{y,\text{floor}}^2 $$
struct DecoupledVariances {
    double var_x_m2{1.0};
    double var_y_m2{1.0};
    double mean_x_m{1.0};
};

// Computes decoupled longitudinal/lateral variances and mean forward depth for a correspondence.
[[nodiscard]] DecoupledVariances compute_decoupled_variances(
    const ConeCorrespondence& corr,
    const camera::ConeNoiseModelConfig& noise_model
) noexcept;

// Expands an optional subset index list into explicit correspondence indices (0..total_count-1 when empty).
[[nodiscard]] std::vector<size_t> resolve_active_indices(
    size_t total_count,
    std::span<const size_t> subset_indices
);

// Computes the spatial RMS spread of indexed current-frame observations around their centroid.
[[nodiscard]] utils::Length compute_inlier_spatial_spread(
    std::span<const ConeCorrespondence> correspondences,
    std::span<const size_t> active_indices
);

// Returns true when the current-frame positions in active_indices have non-zero spatial spread.
[[nodiscard]] bool has_nondegenerate_point_spread(
    std::span<const ConeCorrespondence> correspondences,
    std::span<const size_t> active_indices
);

// Extracts consecutive-frame matched cone correspondences from active tracks and rejects near-horizon outliers.
[[nodiscard]] ExtractedCorrespondences extract_correspondences(
    const std::vector<tracking::ConeTrack>& tracks,
    const CorrespondenceFilterConfig& filter,
    const camera::ConeNoiseModelConfig& noise_model
);

} // namespace odometry

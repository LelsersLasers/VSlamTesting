#include "odometry/se2_correspondence.hpp"

#include <algorithm>
#include <numeric>
#include <utility>

#include <Eigen/Core>

#include "geometry/covariance.hpp"
#include "geometry/kabsch.hpp"

namespace odometry {

namespace {

// Returns true when an observation is too distant or has extreme near-horizon covariance.
[[nodiscard]] bool is_near_horizon_or_unreliable(
    const camera::LocalConeObservation& obs,
    const CorrespondenceFilterConfig& filter,
    const camera::ConeNoiseModelConfig& noise_model
) noexcept {
    if (utils::norm(obs.position) > filter.max_registration_range) {
        return true;
    }
    const Eigen::Matrix2d cov_m2 = utils::siValue(obs.covariance);
    return geometry::max_eigenvalue_2x2(cov_m2) >
           utils::siValue(noise_model.max_observation_variance);
}

} // namespace

DecoupledVariances compute_decoupled_variances(
    const ConeCorrespondence& corr,
    const camera::ConeNoiseModelConfig& noise_model
) noexcept {
    const Eigen::Vector2d p_m = utils::siValue(corr.curr_observation.position);
    const Eigen::Vector2d q_m = utils::siValue(corr.prev_observation.position);
    const Eigen::Matrix2d dec_p = geometry::decouple_vehicle_ray_covariance(
        utils::siValue(corr.curr_observation.covariance),
        utils::length(0.0),
        utils::length(0.0),
        noise_model.uncorrelated_radial_lateral_weight
    );
    const Eigen::Matrix2d dec_q = geometry::decouple_vehicle_ray_covariance(
        utils::siValue(corr.prev_observation.covariance),
        utils::length(0.0),
        utils::length(0.0),
        noise_model.uncorrelated_radial_lateral_weight
    );

    const double floor_x_m = utils::siValue(noise_model.longitudinal_sigma_floor);
    const double floor_y_m = utils::siValue(noise_model.lateral_sigma_floor);
    const double mean_x_m = std::max(1.0, 0.5 * (p_m.x() + q_m.x()));

    return DecoupledVariances{
        .var_x_m2 = dec_p(0, 0) + dec_q(0, 0) + floor_x_m * floor_x_m,
        .var_y_m2 = dec_p(1, 1) + dec_q(1, 1) + floor_y_m * floor_y_m,
        .mean_x_m = mean_x_m
    };
}

std::vector<size_t> resolve_active_indices(
    size_t total_count,
    std::span<const size_t> subset_indices
) {
    if (!subset_indices.empty()) {
        return std::vector<size_t>(subset_indices.begin(), subset_indices.end());
    }
    std::vector<size_t> all_indices(total_count);
    std::iota(all_indices.begin(), all_indices.end(), 0);
    return all_indices;
}

utils::Length compute_inlier_spatial_spread(
    std::span<const ConeCorrespondence> correspondences,
    std::span<const size_t> active_indices
) {
    if (active_indices.size() < 2) {
        return utils::length(0.0);
    }
    std::vector<Eigen::Vector2d> points_m;
    points_m.reserve(active_indices.size());
    for (size_t idx : active_indices) {
        points_m.push_back(utils::siValue(correspondences[idx].curr_observation.position));
    }
    return geometry::compute_rms_point_spread(points_m);
}

bool has_nondegenerate_point_spread(
    std::span<const ConeCorrespondence> correspondences,
    std::span<const size_t> active_indices
) {
    if (active_indices.size() < 2) {
        return false;
    }
    const double rms_m =
        utils::siValue(compute_inlier_spatial_spread(correspondences, active_indices));
    return static_cast<double>(active_indices.size()) * rms_m * rms_m > 1.0e-8;
}

ExtractedCorrespondences extract_correspondences(
    const std::vector<tracking::ConeTrack>& tracks,
    const CorrespondenceFilterConfig& filter,
    const camera::ConeNoiseModelConfig& noise_model
) {
    ExtractedCorrespondences result;
    result.correspondences.reserve(tracks.size());

    for (const tracking::ConeTrack& track : tracks) {
        // Require consecutive-frame observation match (missed_frames == 0 and valid previous observation).
        if (track.missed_frames > 0 || !track.prev_matched_observation.has_value()) {
            continue;
        }
        // Only use Confirmed tracks or Tentative tracks meeting the consecutive match requirement.
        if (track.state == tracking::TrackState::Lost ||
            track.consecutive_hits < filter.min_track_consecutive_hits) {
            continue;
        }

        const camera::LocalConeObservation& prev_obs = *track.prev_matched_observation;
        const camera::LocalConeObservation& curr_obs = track.latest_observation;

        // Reject near-horizon projections or observations with excessive depth variance.
        if (is_near_horizon_or_unreliable(prev_obs, filter, noise_model) ||
            is_near_horizon_or_unreliable(curr_obs, filter, noise_model)) {
            ++result.near_horizon_rejected_count;
            continue;
        }

        ConeCorrespondence corr{
            .track_id = track.id,
            .track_state = track.state,
            .prev_observation = prev_obs,
            .curr_observation = curr_obs,
            .consensus_priority = 1.0
        };
        const DecoupledVariances vars = compute_decoupled_variances(corr, noise_model);
        const double state_factor = (track.state == tracking::TrackState::Confirmed)
            ? 1.0
            : filter.tentative_track_weight;
        corr.consensus_priority =
            state_factor / std::max(1.0e-4, vars.var_x_m2 + vars.var_y_m2);

        result.correspondences.push_back(std::move(corr));
    }

    return result;
}

} // namespace odometry

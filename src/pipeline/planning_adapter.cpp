#include "pipeline/planning_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "utils/quantities.hpp"

namespace pipeline {

namespace {

[[nodiscard]] std::optional<double> compute_pre_abeam_lateral_y_m(
    std::span<const mapping::LandmarkObservationRecord> history,
    double min_pre_abeam_x_m,
    double max_reliable_longitudinal_m,
    double distance_decay
) noexcept {
    if (history.empty()) {
        return std::nullopt;
    }
    double sum_y_m = 0.0;
    double sum_w = 0.0;
    for (const mapping::LandmarkObservationRecord& rec : history) {
        const double x_v = utils::siValue(utils::x(rec.local_observation.position));
        const double y_v = utils::siValue(utils::y(rec.local_observation.position));
        if (std::isfinite(x_v) &&
            std::isfinite(y_v) &&
            x_v >= min_pre_abeam_x_m &&
            x_v <= max_reliable_longitudinal_m &&
            std::abs(y_v) <= max_reliable_longitudinal_m) {
            const double w = 1.0 / (1.0 + distance_decay * x_v * x_v);
            sum_y_m += w * y_v;
            sum_w += w;
        }
    }
    if (sum_w > 1.0e-6) {
        return sum_y_m / sum_w;
    }
    return std::nullopt;
}

[[nodiscard]] std::optional<double> compute_single_obs_pre_abeam_lateral_y_m(
    const utils::Position2d& local_pos,
    double min_pre_abeam_x_m,
    double max_reliable_longitudinal_m
) noexcept {
    const double x_v = utils::siValue(utils::x(local_pos));
    const double y_v = utils::siValue(utils::y(local_pos));
    if (std::isfinite(x_v) &&
        std::isfinite(y_v) &&
        x_v >= min_pre_abeam_x_m &&
        x_v <= max_reliable_longitudinal_m &&
        std::abs(y_v) <= max_reliable_longitudinal_m) {
        return y_v;
    }
    return std::nullopt;
}

} // namespace

std::vector<planning::PlanningCone> adapt_landmarks_to_planning_cones(
    std::span<const mapping::GlobalLandmark> landmarks,
    const planning::TrackReconstructorConfig& config
) {
    const double min_pre_abeam_x_m = utils::siValue(config.classifier.pre_abeam_min_x);
    const double max_reliable_longitudinal_m =
        std::max(1.0, utils::siValue(config.max_reliable_longitudinal_range));
    const double decay = config.classifier.pre_abeam_distance_decay;

    std::vector<planning::PlanningCone> cones;
    cones.reserve(landmarks.size());
    for (const mapping::GlobalLandmark& lm : landmarks) {
        if (!lm.is_active()) {
            continue;
        }
        cones.push_back(planning::PlanningCone{
            .id = lm.id,
            .position = lm.position,
            .color = lm.color,
            .color_evidence = lm.color_evidence,
            .confirmed = (lm.status == mapping::LandmarkStatus::Confirmed),
            .is_local_extension = false,
            .created_frame = lm.created_frame,
            .last_observed_frame = lm.last_observed_frame,
            .pre_abeam_lateral_y_m = compute_pre_abeam_lateral_y_m(
                lm.observation_history,
                min_pre_abeam_x_m,
                max_reliable_longitudinal_m,
                decay
            )
        });
    }
    return cones;
}

std::vector<planning::TrajectoryPose> adapt_trajectory_to_planning_poses(
    std::span<const odometry::TrajectoryNode> trajectory
) {
    std::vector<planning::TrajectoryPose> poses;
    poses.reserve(trajectory.size());
    for (const odometry::TrajectoryNode& node : trajectory) {
        poses.push_back(planning::TrajectoryPose{
            .world_from_vehicle = node.world_from_vehicle,
            .frame_index = node.frame_index
        });
    }
    return poses;
}

planning::TrackReconstructionInput build_planning_input(
    std::span<const mapping::GlobalLandmark> landmarks,
    std::span<const odometry::TrajectoryNode> trajectory,
    const loop_closure::LoopClosureResult& loop_closure,
    std::span<const tracking::ConeTrack> local_tracks,
    const std::optional<geometry::Pose2d>& current_pose,
    const planning::TrackReconstructorConfig& config
) {
    planning::TrackReconstructionInput input;
    input.input_landmarks_count = landmarks.size();
    input.lap = planning::LapContext{
        .lap_completed = loop_closure.diagnostics.lap_completed,
        .first_lap_completion_frame = loop_closure.diagnostics.first_lap_completion_frame
    };
    input.trajectory = adapt_trajectory_to_planning_poses(trajectory);
    input.cones = adapt_landmarks_to_planning_cones(landmarks, config);

    const bool use_local_extension =
        config.enable_local_cone_extension &&
        !loop_closure.diagnostics.lap_completed &&
        !local_tracks.empty();
    if (!use_local_extension) {
        return input;
    }

    size_t confirmed_global_count = 0;
    uint64_t max_global_id = 0;
    for (const mapping::GlobalLandmark& lm : landmarks) {
        if (lm.status == mapping::LandmarkStatus::Confirmed) {
            ++confirmed_global_count;
        }
        max_global_id = std::max(max_global_id, lm.id.value);
    }

    const bool cold_start =
        (confirmed_global_count < config.classifier.cold_start_min_confirmed_landmarks);
    const uint32_t min_hits = cold_start
        ? 1u
        : std::max(1u, config.min_local_hits_for_extension);
    const geometry::Pose2d pose = current_pose.has_value()
        ? *current_pose
        : (trajectory.empty()
            ? geometry::Pose2d::identity()
            : trajectory.back().world_from_vehicle);
    const uint64_t current_frame =
        trajectory.empty() ? 0 : trajectory.back().frame_index.value;

    // Collect world positions of global landmarks that separate_boundary_cones will select,
    // so local tracks near an existing global landmark are deduplicated cleanly.
    std::vector<utils::Position2d> occupied_positions;
    occupied_positions.reserve(input.cones.size() + local_tracks.size());
    for (const planning::PlanningCone& cone : input.cones) {
        if (cold_start || cone.confirmed) {
            occupied_positions.push_back(cone.position);
        }
    }

    const double min_x_m = utils::siValue(config.min_local_extension_x);
    const double max_range_m = utils::siValue(config.max_local_extension_range);
    const utils::Length dedup_radius = config.local_cone_dedup_radius;
    const double min_pre_abeam_x_m = utils::siValue(config.classifier.pre_abeam_min_x);
    const double max_reliable_longitudinal_m =
        std::max(1.0, utils::siValue(config.max_reliable_longitudinal_range));

    uint64_t next_synthetic_id = max_global_id + 1'000'000ULL;
    input.cones.reserve(input.cones.size() + local_tracks.size());

    for (const tracking::ConeTrack& track : local_tracks) {
        if (track.missed_frames > 0 || track.total_hits < min_hits) {
            continue;
        }
        const utils::Position2d local_pos = track.current_observation_or_state_position();
        const double x_v = utils::siValue(utils::x(local_pos));
        const double range_m = utils::siValue(utils::norm(local_pos));
        if (x_v < min_x_m || range_m > max_range_m) {
            continue;
        }

        const utils::Position2d world_pos = pose.transform_point(local_pos);
        bool near_existing = false;
        for (const utils::Position2d& existing_pos : occupied_positions) {
            if (utils::distance(world_pos, existing_pos) <= dedup_radius) {
                near_existing = true;
                break;
            }
        }
        if (near_existing) {
            continue;
        }

        // Keep cold-start local extensions non-confirmed so separate_boundary_cones does not exceed
        // min_confirmed_landmarks_before_fallback and drop tentative global landmarks that already
        // deduplicated nearby local tracks.
        input.cones.push_back(planning::PlanningCone{
            .id = utils::LandmarkId{next_synthetic_id++},
            .position = world_pos,
            .color = track.color,
            .color_evidence = track.color_evidence,
            .confirmed = !cold_start,
            .is_local_extension = true,
            .created_frame = current_frame,
            .last_observed_frame = current_frame,
            .pre_abeam_lateral_y_m = compute_single_obs_pre_abeam_lateral_y_m(
                track.latest_observation.position,
                min_pre_abeam_x_m,
                max_reliable_longitudinal_m
            )
        });

        occupied_positions.push_back(world_pos);
        ++input.local_extension_cones_count;
    }

    return input;
}

} // namespace pipeline

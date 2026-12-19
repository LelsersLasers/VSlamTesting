#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "geometry/frames.hpp"
#include "utils/cone_types.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace planning {

// Pure geometric + semantic cone input to track reconstruction (decoupled from mapping and tracking).
struct PlanningCone {
    utils::LandmarkId id{};
    utils::Position2d position{utils::pos2d(0.0, 0.0)};
    utils::ConeColor color{utils::ConeColor::Unknown};
    utils::ColorEvidence color_evidence{};
    bool confirmed{true};
    bool is_local_extension{false};
    uint64_t created_frame{0};
    uint64_t last_observed_frame{0};
    // Optional close-range weighted lateral offset (meters, +left) in vehicle frame for pre-abeam cones.
    std::optional<double> pre_abeam_lateral_y_m{};
};

// Minimal trajectory pose sample for abeam cone classification and single-lap corridor search.
struct TrajectoryPose {
    geometry::Pose2d world_from_vehicle{geometry::Pose2d::identity()};
    utils::FrameIndex frame_index{};
};

// Minimal lap-closure metadata supplied by upstream loop closure.
struct LapContext {
    bool lap_completed{false};
    std::optional<uint64_t> first_lap_completion_frame{};
};

// Complete self-contained input bundle for TrackReconstructor::reconstruct.
struct TrackReconstructionInput {
    std::vector<PlanningCone> cones{};
    std::vector<TrajectoryPose> trajectory{};
    LapContext lap{};
    size_t input_landmarks_count{0};
    size_t local_extension_cones_count{0};
};

} // namespace planning

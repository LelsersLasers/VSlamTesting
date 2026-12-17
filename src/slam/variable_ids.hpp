#pragma once

#include <cstdint>

#include "utils/ids.hpp"

namespace slam {

inline constexpr uint64_t LANDMARK_VARIABLE_TAG = uint64_t{1} << 62;
inline constexpr uint64_t VARIABLE_ID_PAYLOAD_MASK = LANDMARK_VARIABLE_TAG - uint64_t{1};

// Maps a trajectory PoseId deterministically into the lower VariableId namespace [1, 2^62 - 1].
// Returns VariableId::invalid() if pose_id is 0 or exceeds the 62-bit payload range.
[[nodiscard]] constexpr utils::VariableId pose_variable_id(utils::PoseId pose_id) noexcept {
    return (pose_id.is_valid() && pose_id.value < LANDMARK_VARIABLE_TAG)
        ? utils::VariableId{pose_id.value}
        : utils::VariableId::invalid();
}

// Maps a persistent LandmarkId deterministically into the tagged VariableId namespace [2^62 + 1, 2^63 - 1].
// Returns VariableId::invalid() if landmark_id is 0 or exceeds the 62-bit payload range.
[[nodiscard]] constexpr utils::VariableId landmark_variable_id(
    utils::LandmarkId landmark_id
) noexcept {
    return (landmark_id.is_valid() && landmark_id.value < LANDMARK_VARIABLE_TAG)
        ? utils::VariableId{LANDMARK_VARIABLE_TAG | landmark_id.value}
        : utils::VariableId::invalid();
}

// Returns true when variable_id belongs to the trajectory pose namespace [1, 2^62 - 1].
[[nodiscard]] constexpr bool is_pose_variable(utils::VariableId variable_id) noexcept {
    return variable_id.is_valid() && variable_id.value < LANDMARK_VARIABLE_TAG;
}

// Returns true when variable_id belongs to the landmark namespace [2^62 + 1, 2^63 - 1].
[[nodiscard]] constexpr bool is_landmark_variable(utils::VariableId variable_id) noexcept {
    const uint64_t payload = variable_id.value & VARIABLE_ID_PAYLOAD_MASK;
    return (variable_id.value & LANDMARK_VARIABLE_TAG) != 0 &&
           (variable_id.value >> 63) == 0 &&
           payload != 0;
}

// Decodes a trajectory PoseId from a pose VariableId, or PoseId::invalid() if not a pose variable.
[[nodiscard]] constexpr utils::PoseId decode_pose_id(utils::VariableId variable_id) noexcept {
    return is_pose_variable(variable_id)
        ? utils::PoseId{variable_id.value}
        : utils::PoseId::invalid();
}

// Decodes a persistent LandmarkId from a landmark VariableId, or LandmarkId::invalid() if not a landmark variable.
[[nodiscard]] constexpr utils::LandmarkId decode_landmark_id(
    utils::VariableId variable_id
) noexcept {
    return is_landmark_variable(variable_id)
        ? utils::LandmarkId{variable_id.value & VARIABLE_ID_PAYLOAD_MASK}
        : utils::LandmarkId::invalid();
}

} // namespace slam

#pragma once

#include <compare>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>

namespace utils {

// Strongly typed 64-bit identifier wrapper preventing accidental mixing of ID domains.
template <typename Tag>
struct StrongId {
    uint64_t value{0};

    // Returns true when the identifier holds a non-zero assigned value.
    [[nodiscard]] constexpr bool is_valid() const noexcept {
        return this->value != 0;
    }

    // Returns the sentinel invalid identifier (value == 0).
    [[nodiscard]] static constexpr StrongId invalid() noexcept {
        return StrongId{0};
    }

    friend constexpr auto operator<=>(StrongId, StrongId) = default;
};

// Distinct identifier types for frames, detections, tracks, map landmarks, trajectory poses, and factor-graph variables.
using FrameIndex  = StrongId<struct FrameIndexTag>;
using DetectionId = StrongId<struct DetectionIdTag>;
using TrackId     = StrongId<struct TrackIdTag>;
using LandmarkId  = StrongId<struct LandmarkIdTag>;
using PoseId      = StrongId<struct PoseIdTag>;
using VariableId  = StrongId<struct VariableIdTag>;

inline constexpr uint64_t LANDMARK_VARIABLE_TAG = uint64_t{1} << 62;
inline constexpr uint64_t VARIABLE_ID_PAYLOAD_MASK = LANDMARK_VARIABLE_TAG - uint64_t{1};

// Maps a trajectory PoseId deterministically into the lower VariableId namespace [1, 2^62 - 1].
// Returns VariableId::invalid() if pose_id is 0 or exceeds the 62-bit payload range.
[[nodiscard]] constexpr VariableId pose_variable_id(PoseId pose_id) noexcept {
    return (pose_id.is_valid() && pose_id.value < LANDMARK_VARIABLE_TAG)
        ? VariableId{pose_id.value}
        : VariableId::invalid();
}

// Maps a persistent LandmarkId deterministically into the tagged VariableId namespace [2^62 + 1, 2^63 - 1].
// Returns VariableId::invalid() if landmark_id is 0 or exceeds the 62-bit payload range.
[[nodiscard]] constexpr VariableId landmark_variable_id(LandmarkId landmark_id) noexcept {
    return (landmark_id.is_valid() && landmark_id.value < LANDMARK_VARIABLE_TAG)
        ? VariableId{LANDMARK_VARIABLE_TAG | landmark_id.value}
        : VariableId::invalid();
}

// Returns true when variable_id belongs to the trajectory pose namespace [1, 2^62 - 1].
[[nodiscard]] constexpr bool is_pose_variable(VariableId variable_id) noexcept {
    return variable_id.is_valid() && variable_id.value < LANDMARK_VARIABLE_TAG;
}

// Returns true when variable_id belongs to the landmark namespace [2^62 + 1, 2^63 - 1].
[[nodiscard]] constexpr bool is_landmark_variable(VariableId variable_id) noexcept {
    const uint64_t payload = variable_id.value & VARIABLE_ID_PAYLOAD_MASK;
    return (variable_id.value & LANDMARK_VARIABLE_TAG) != 0 &&
           (variable_id.value >> 63) == 0 &&
           payload != 0;
}

// Decodes a trajectory PoseId from a pose VariableId, or PoseId::invalid() if not a pose variable.
[[nodiscard]] constexpr PoseId decode_pose_id(VariableId variable_id) noexcept {
    return is_pose_variable(variable_id) ? PoseId{variable_id.value} : PoseId::invalid();
}

// Decodes a persistent LandmarkId from a landmark VariableId, or LandmarkId::invalid() if not a landmark variable.
[[nodiscard]] constexpr LandmarkId decode_landmark_id(VariableId variable_id) noexcept {
    return is_landmark_variable(variable_id)
        ? LandmarkId{variable_id.value & VARIABLE_ID_PAYLOAD_MASK}
        : LandmarkId::invalid();
}

} // namespace utils

namespace std {

template <typename Tag>
struct hash<utils::StrongId<Tag>> {
    [[nodiscard]] size_t operator()(const utils::StrongId<Tag>& id) const noexcept {
        return std::hash<uint64_t>{}(id.value);
    }
};

template <typename Tag, typename CharT>
struct formatter<utils::StrongId<Tag>, CharT> : formatter<uint64_t, CharT> {
    template <typename FormatContext>
    auto format(const utils::StrongId<Tag>& id, FormatContext& ctx) const {
        return formatter<uint64_t, CharT>::format(id.value, ctx);
    }
};

} // namespace std

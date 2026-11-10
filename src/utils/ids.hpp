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

// Distinct identifier types for detections, tracks, map landmarks, trajectory poses, and factor-graph variables.
using DetectionId = StrongId<struct DetectionIdTag>;
using TrackId     = StrongId<struct TrackIdTag>;
using LandmarkId  = StrongId<struct LandmarkIdTag>;
using PoseId      = StrongId<struct PoseIdTag>;
using VariableId  = StrongId<struct VariableIdTag>;

inline constexpr uint64_t LANDMARK_VARIABLE_TAG = uint64_t{1} << 62;

// Maps a trajectory PoseId deterministically into the lower VariableId namespace.
[[nodiscard]] constexpr VariableId pose_variable_id(PoseId pose_id) noexcept {
    const uint64_t raw = pose_id.value & (~LANDMARK_VARIABLE_TAG);
    return (pose_id.is_valid() && raw != 0) ? VariableId{raw} : VariableId::invalid();
}

// Maps a persistent LandmarkId deterministically into the high-bit tagged VariableId namespace.
[[nodiscard]] constexpr VariableId landmark_variable_id(LandmarkId landmark_id) noexcept {
    return landmark_id.is_valid()
        ? VariableId{LANDMARK_VARIABLE_TAG | landmark_id.value}
        : VariableId::invalid();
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

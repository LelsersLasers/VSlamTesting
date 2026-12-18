#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include "geometry/se2.hpp"
#include "loop_closure/loop_closure_types.hpp"
#include "mapping/landmark_types.hpp"

namespace loop_closure {

// Tracks cumulative/lap arc length, start-zone departure, verified start-zone map correspondences,
// and full-lap completion state independently of constellation matching.
class LapTracker {
public:
    void reset() noexcept;

    // Records that a full-DOF SE(2) lock was verified at the current cumulative arc length.
    void record_full_se2_lock() noexcept {
        this->last_full_se2_arc_length_m_ = this->total_arc_length_m_;
        this->has_full_se2_lock_history_ = true;
    }

    // Advances arc length & excursion, counts inter-pass and start-zone matches, and evaluates lap completion.
    // Returns true when this frame had a verified closure or at least one inter-pass match.
    bool update_post_association(
        uint64_t current_frame,
        const geometry::Pose2d& current_pose,
        std::span<const mapping::GlobalLandmark> landmarks,
        std::span<const mapping::FrameLandmarkAssociation> associations,
        const LoopClosureConfig& config,
        LoopClosureResult& result
    );

    [[nodiscard]] double total_arc_length_m() const noexcept {
        return this->total_arc_length_m_;
    }

    [[nodiscard]] bool has_full_se2_lock_history() const noexcept {
        return this->has_full_se2_lock_history_;
    }

    [[nodiscard]] double arc_length_since_full_se2_lock_m() const noexcept {
        return std::max(0.0, this->total_arc_length_m_ - this->last_full_se2_arc_length_m_);
    }

    [[nodiscard]] uint32_t completed_lap_count() const noexcept {
        return this->completed_lap_count_;
    }

    [[nodiscard]] bool has_completed_lap() const noexcept {
        return this->completed_lap_count_ > 0;
    }

    [[nodiscard]] std::optional<uint64_t> first_lap_completion_frame() const noexcept {
        return this->first_lap_completion_frame_;
    }

private:
    bool lap_tracking_initialized_{false};
    uint64_t initial_start_frame_{1};
    uint64_t current_lap_start_frame_{1};
    geometry::Pose2d start_pose_{geometry::Pose2d::identity()};
    geometry::Pose2d prev_pose_{geometry::Pose2d::identity()};
    double total_arc_length_m_{0.0};
    double current_lap_arc_length_m_{0.0};
    double last_full_se2_arc_length_m_{0.0};
    bool has_full_se2_lock_history_{false};
    double max_excursion_from_start_m_{0.0};
    bool departed_start_zone_{false};
    uint32_t completed_lap_count_{0};
    std::optional<uint64_t> first_lap_completion_frame_{};
};

} // namespace loop_closure

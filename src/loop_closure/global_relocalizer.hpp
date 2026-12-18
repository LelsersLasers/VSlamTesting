#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "geometry/se2.hpp"
#include "loop_closure/constellation_matcher.hpp"
#include "loop_closure/loop_closure_types.hpp"
#include "mapping/landmark_types.hpp"
#include "utils/ids.hpp"

namespace loop_closure {

// Pose-prior-free global map relocalizer using a hypothesize-and-verify state machine:
// seeds a candidate via full-map constellation search, then propagates it via odometry
// across multiple frames/meters and unique landmarks before confirming relocalization.
class GlobalRelocalizer {
public:
    void reset() noexcept {
        this->pending_.reset();
    }

    // Attempts global relocalization when a full lap has completed and local tracking has lost lock.
    void evaluate(
        std::span<const QueryCone> query_cones,
        std::span<const mapping::GlobalLandmark> landmarks,
        uint64_t current_frame,
        const geometry::Pose2d& predicted_pose,
        const LoopClosureConfig& config,
        LoopClosureResult& result,
        size_t& total_candidates_evaluated,
        size_t& total_closures_verified,
        size_t& total_ambiguous_rejected
    );

private:
    struct PendingGlobalRelocalization {
        uint64_t last_verified_frame{0};
        geometry::Pose2d last_predicted_pose{geometry::Pose2d::identity()};
        geometry::Pose2d last_candidate_pose{geometry::Pose2d::identity()};
        double accumulated_travel_m{0.0};
        uint32_t consistent_frames{0};
        uint32_t consecutive_misses{0};
        std::vector<utils::LandmarkId> confirmed_landmark_ids{};
    };

    std::optional<PendingGlobalRelocalization> pending_{};
};

} // namespace loop_closure

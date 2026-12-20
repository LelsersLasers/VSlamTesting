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
#include "odometry/monocular_odometry.hpp"
#include "tracking/cone_tracker.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace loop_closure {

// Stateful mapped-cone relocalizer for temporary tracking loss (EstimatorState::Lost).
// Runs a two-tier hypothesize-and-verify recovery flow:
//   Tier 1: Time-bounded local constellation search around the last known pre-loss pose
//           against all Confirmed landmarks (including recently mapped Lap-1 cones).
//   Tier 2: Pose-prior-free full-map constellation search fallback when local search fails.
// Keeps mapping safely gated (Lost / Relocalizing) until multi-frame verification succeeds.
class TrackingLossRelocalizer {
public:
    void reset() noexcept;

    // Records the latest valid (non-Lost) vehicle pose and timestamp as the local recovery prior.
    void record_valid_pose(const odometry::OdometryResult& odometry) noexcept;

    // Activates recovery mode when odometry reports Lost and the map contains enough Confirmed cones.
    [[nodiscard]] bool maybe_activate_on_loss(
        const odometry::OdometryResult& odometry,
        std::span<const mapping::GlobalLandmark> landmarks,
        const LoopClosureConfig& config
    ) noexcept;

    [[nodiscard]] bool is_active() const noexcept {
        return this->active_;
    }

    // Returns true for a short grace window after recovery so landmarks seen before a medium
    // dropout can re-associate without hitting the inter-pass frame-gap floor.
    [[nodiscard]] bool in_reassociation_grace_window(
        uint64_t current_frame,
        const LoopClosureConfig& config
    ) const noexcept;

    [[nodiscard]] size_t total_recoveries_verified() const noexcept {
        return this->total_recoveries_verified_;
    }

    // Evaluates one frame while tracking-loss recovery is active, populating `result`.
    // When `lap_completed` is false and healthy local VO runs for `recovery_open_loop_fallback_frames`
    // without a map match (e.g. car drove past all Lap-1 cones into unmapped track), gracefully
    // releases recovery mode instead of deadlocking.
    void evaluate(
        std::span<const tracking::ConeTrack> tracks,
        const odometry::OdometryResult& predicted_odometry,
        std::span<const mapping::GlobalLandmark> landmarks,
        bool lap_completed,
        const LoopClosureConfig& config,
        LoopClosureResult& result,
        size_t& total_candidates_evaluated,
        size_t& total_closures_verified,
        size_t& total_ambiguous_rejected
    );

private:
    struct PendingRecoveryHypothesis {
        uint64_t last_verified_frame{0};
        geometry::Pose2d last_candidate_pose{geometry::Pose2d::identity()};
        double accumulated_travel_m{0.0};
        uint32_t consistent_frames{0};
        uint32_t consecutive_misses{0};
        bool is_local_seed{true};
        std::vector<utils::LandmarkId> confirmed_landmark_ids{};
    };

    void finalize_confirmed_recovery(
        const LoopClosureCandidate& verified,
        std::span<const QueryCone> query_cones,
        std::span<const mapping::GlobalLandmark> landmarks,
        const odometry::OdometryResult& predicted_odometry,
        const LoopClosureConfig& config,
        LoopClosureResult& result,
        size_t& total_closures_verified
    );

    bool active_{false};
    bool has_last_known_pose_{false};
    geometry::Pose2d last_known_pose_{geometry::Pose2d::identity()};
    utils::Duration last_known_timestamp_{utils::duration(0.0)};
    uint64_t last_known_frame_{0};
    odometry::ScaleObservability last_valid_scale_observability_{
        odometry::ScaleObservability::Approximate
    };

    std::optional<PendingRecoveryHypothesis> pending_{};
    std::optional<uint64_t> last_recovered_frame_{};
    uint32_t consecutive_unmatched_vo_frames_{0};
    geometry::Pose2d accumulated_fallback_vo_delta_{geometry::Pose2d::identity()};
    size_t total_recoveries_verified_{0};
};

} // namespace loop_closure

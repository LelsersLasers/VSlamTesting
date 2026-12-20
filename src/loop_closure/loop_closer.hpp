#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "geometry/se2.hpp"
#include "loop_closure/global_relocalizer.hpp"
#include "loop_closure/lap_tracker.hpp"
#include "loop_closure/loop_closure_types.hpp"
#include "mapping/global_cone_map.hpp"
#include "odometry/monocular_odometry.hpp"
#include "tracking/cone_tracker.hpp"
#include "utils/quantities.hpp"

namespace loop_closure {

// Returns true when active inter-pass correspondences provide a full-DOF SE(2) pose lock
// (sufficient match count, non-degenerate Kabsch spatial spread for yaw observability, and
// bounded world-frame RMS alignment residual).
[[nodiscard]] bool has_observable_inter_pass_se2_lock(
    const LoopClosureResult& loop_closure,
    const geometry::Pose2d& world_from_vehicle,
    size_t min_correspondences,
    double min_spread_sq_m2,
    utils::Length max_rms_residual
) noexcept;

// Combined output of stepping LoopCloser + GlobalConeMap together for a single frame.
struct MapLoopClosureStepResult {
    mapping::GlobalMapResult map{};
    LoopClosureResult loop_closure{};
};

// Executes the complete acyclic per-frame LoopCloser <-> GlobalConeMap coordination:
// 1) loop_closer.evaluate(...) -> 2) global_map.associate_and_fuse(...) ->
// 3) loop_closer.update_post_association(...) -> 4) global_map.finalize_frame(...).
[[nodiscard]] MapLoopClosureStepResult step_map_with_loop_closure(
    mapping::GlobalConeMap& global_map,
    class LoopCloser& loop_closer,
    const std::vector<tracking::ConeTrack>& tracks,
    const odometry::OdometryResult& predicted_odometry
);

// Stateful loop-closure coordinator composing Phase-2 track-lock alignment, Phase-1 local
// constellation verification, post-lap global relocalization, and verified lap tracking.
class LoopCloser {
public:
    explicit LoopCloser(const LoopClosureConfig& config = {});

    // Resets stateful closed-loop tracking, global relocalization, and lap-completion counters.
    void reset() noexcept;

    // Generates revisited-place candidates, geometrically verifies them against Confirmed landmarks,
    // rejects ambiguous/repeated patterns, and returns the aligned odometry pose for map association.
    [[nodiscard]] LoopClosureResult evaluate(
        std::span<const tracking::ConeTrack> tracks,
        const odometry::OdometryResult& predicted_odometry,
        std::span<const mapping::GlobalLandmark> landmarks
    );

    // Finalizes inter-pass match state and evaluates verified lap completion after GlobalConeMap
    // completes current-frame data association.
    void update_post_association(
        uint64_t current_frame,
        const geometry::Pose2d& current_pose,
        std::span<const mapping::GlobalLandmark> landmarks,
        std::span<const mapping::FrameLandmarkAssociation> associations,
        LoopClosureResult& result
    );

    [[nodiscard]] const LoopClosureConfig& config() const noexcept {
        return this->config_;
    }

    [[nodiscard]] uint32_t completed_lap_count() const noexcept {
        return this->lap_tracker_.completed_lap_count();
    }

    [[nodiscard]] bool has_completed_lap() const noexcept {
        return this->lap_tracker_.has_completed_lap();
    }

    [[nodiscard]] bool is_relocalizing() const noexcept {
        return this->post_lap_tracking_lost_;
    }

private:
    LoopClosureConfig config_{};
    std::optional<uint64_t> last_inter_pass_match_frame_{};
    GlobalRelocalizer global_relocalizer_{};
    LapTracker lap_tracker_{};

    bool post_lap_tracking_lost_{false};
    odometry::ScaleObservability last_valid_scale_observability_{
        odometry::ScaleObservability::Approximate
    };

    size_t total_candidates_evaluated_{0};
    size_t total_closures_verified_{0};
    size_t total_ambiguous_rejected_{0};
    size_t total_relocalizations_verified_{0};
};

} // namespace loop_closure

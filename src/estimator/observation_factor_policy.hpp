#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Core>

#include "estimator/active_window_selector.hpp"
#include "estimator/slam_backend_config.hpp"
#include "mapping/landmark_types.hpp"
#include "slam/factor_graph.hpp"
#include "slam/state.hpp"
#include "utils/ids.hpp"

namespace estimator {

// Per-pose summary of constraining multi-view landmarks (landmarks observed by >= 2 poses in the graph).
// Because landmarks are iterated once in outer order and observations are deduplicated per pose,
// `landmark_ids` is naturally sorted in ascending order of insertion without needing a hash set.
struct PoseMultiviewSummary {
    std::vector<utils::LandmarkId> landmark_ids{};
    std::vector<Eigen::Vector2d> local_positions_m{};
};

// Counts landmarks present in both pose summaries using a two-pointer scan on sorted landmark_ids.
[[nodiscard]] size_t count_shared_landmarks(
    const PoseMultiviewSummary& prev_summary,
    const PoseMultiviewSummary& curr_summary
) noexcept;

// Summary counts returned after registering active landmark variables and cone observation factors.
struct LandmarkFactorCounts {
    size_t landmark_variables{0};
    size_t prior_factors{0};
    size_t cone_factors{0};
    size_t anchored_landmarks{0};
};

// Adds active 2D landmark variables, historical LandmarkPriorFactors, and Pose2dPoint2dFactors to `graph`/`state`.
[[nodiscard]] LandmarkFactorCounts add_landmark_cone_factors(
    const std::vector<mapping::GlobalLandmark>& landmarks,
    const PoseIndexLookup& pose_lookup,
    const std::vector<uint8_t>& active_pose_mask,
    bool need_multiview_summary,
    const ObservationWeightingConfig& obs_config,
    const WindowingConfig& windowing,
    const CadenceConfig& cadence,
    const SlamBuildContext& context,
    slam::State& initial_state,
    slam::FactorGraph& graph,
    std::vector<PoseMultiviewSummary>& multiview_per_pose
);

} // namespace estimator

#pragma once

#include <cstddef>
#include <vector>

#include "estimator/slam_backend_config.hpp"
#include "mapping/landmark_types.hpp"
#include "odometry/monocular_odometry.hpp"
#include "slam/factor_graph.hpp"
#include "slam/state.hpp"

namespace estimator {

// Standalone factor-graph problem constructed from an existing trajectory and persistent cone map.
struct BuiltSlamProblem {
    slam::State initial_state{};
    slam::FactorGraph graph{};
    size_t pose_variable_count{0};
    size_t landmark_variable_count{0};
    size_t prior_factor_count{0};
    size_t cone_factor_count{0};
    size_t relative_pose_factor_count{0};
};

// Initializes State and constructs a FactorGraph from trajectory nodes and persistent global landmarks,
// enforcing the configured backbone / anti-double-counting policy and runtime mapping phase.
[[nodiscard]] BuiltSlamProblem build_slam_problem(
    const std::vector<odometry::TrajectoryNode>& trajectory,
    const std::vector<mapping::GlobalLandmark>& landmarks,
    const SlamBackendConfig& config = {},
    const SlamBuildContext& context = {}
);

} // namespace estimator

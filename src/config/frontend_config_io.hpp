#pragma once

#include "config/system_config.hpp"
#include "config/yaml_reader.hpp"

namespace config::detail {

void load_tracking_config(MapReader& top, SystemConfig& cfg);
void load_odometry_config(MapReader& top, SystemConfig& cfg);

} // namespace config::detail

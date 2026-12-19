#pragma once

#include "config/system_config.hpp"
#include "config/yaml_reader.hpp"

namespace config::detail {

void load_global_mapping_config(MapReader& top, SystemConfig& cfg);
void load_loop_closure_config(MapReader& top, SystemConfig& cfg);

} // namespace config::detail

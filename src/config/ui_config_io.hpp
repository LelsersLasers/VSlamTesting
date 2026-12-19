#pragma once

#include "config/system_config.hpp"
#include "config/yaml_reader.hpp"

namespace config::detail {

void load_ui_config(MapReader& top, SystemConfig& cfg);

} // namespace config::detail

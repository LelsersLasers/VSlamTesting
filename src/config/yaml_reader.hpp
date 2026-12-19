#pragma once

#include <cmath>
#include <concepts>
#include <format>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_set>
#include <utility>

#include <yaml-cpp/yaml.h>

#include "config/system_config.hpp"
#include "utils/quantities.hpp"

namespace config::detail {

// Strict YAML map reader that tracks visited keys, rejects unknown keys, rejects non-finite floats,
// enforces required keys in Strict mode, and provides declarative range-checked unit readers.
class MapReader {
public:
    MapReader(const YAML::Node& node, std::string path, ConfigLoadMode mode)
        : node_(node), path_(std::move(path)), mode_(mode) {
        if (this->node_.IsDefined() && !this->node_.IsNull() && !this->node_.IsMap()) {
            throw std::runtime_error(
                std::format("Config path '{}' must be a YAML mapping.", this->path_)
            );
        }
    }

    [[nodiscard]] std::string child_path(std::string_view key) const {
        if (this->path_.empty()) {
            return std::string(key);
        }
        return std::format("{}.{}", this->path_, key);
    }

    [[nodiscard]] bool has_key(std::string_view key) const {
        return this->node_.IsDefined() && this->node_.IsMap() &&
               this->node_[std::string(key)].IsDefined() &&
               !this->node_[std::string(key)].IsNull();
    }

    template <typename T>
    void read_scalar(std::string_view key, T& target) {
        const std::string key_str(key);
        this->visited_.insert(key_str);
        if (!this->node_.IsDefined() || this->node_.IsNull()) {
            if (this->mode_ == ConfigLoadMode::Strict) {
                throw std::runtime_error(
                    std::format("Missing required config key '{}'.", this->child_path(key))
                );
            }
            return;
        }
        const YAML::Node child = this->node_[key_str];
        if (!child.IsDefined() || child.IsNull()) {
            if (this->mode_ == ConfigLoadMode::Strict) {
                throw std::runtime_error(
                    std::format("Missing required config key '{}'.", this->child_path(key))
                );
            }
            return;
        }
        try {
            target = child.as<T>();
        } catch (const YAML::Exception& ex) {
            throw std::runtime_error(
                std::format("Invalid value for '{}': {}", this->child_path(key), ex.what())
            );
        }
        if constexpr (std::floating_point<T>) {
            if (!std::isfinite(target)) {
                throw std::runtime_error(
                    std::format("Config key '{}' must be finite.", this->child_path(key))
                );
            }
        }
    }

    template <typename T>
    void read_scalar_gt(std::string_view key, T& target, std::type_identity_t<T> min_exclusive) {
        this->read_scalar(key, target);
        if (!(target > min_exclusive)) {
            throw std::runtime_error(
                std::format("Config key '{}' must be > {}.", this->child_path(key), min_exclusive)
            );
        }
    }

    template <typename T>
    void read_scalar_ge(std::string_view key, T& target, std::type_identity_t<T> min_inclusive) {
        this->read_scalar(key, target);
        if (target < min_inclusive) {
            throw std::runtime_error(
                std::format("Config key '{}' must be >= {}.", this->child_path(key), min_inclusive)
            );
        }
    }

    template <typename T>
    void read_scalar_range(
        std::string_view key,
        T& target,
        std::type_identity_t<T> min_inclusive,
        std::type_identity_t<T> max_inclusive
    ) {
        this->read_scalar(key, target);
        if (target < min_inclusive || target > max_inclusive) {
            throw std::runtime_error(
                std::format(
                    "Config key '{}' must lie in [{}, {}].",
                    this->child_path(key),
                    min_inclusive,
                    max_inclusive
                )
            );
        }
    }

    void read_length_m(std::string_view key, utils::Length& target) {
        double v = utils::siValue(target);
        this->read_scalar(key, v);
        target = utils::length(v);
    }

    void read_length_gt_m(std::string_view key, utils::Length& target, double min_exclusive = 0.0) {
        double v = utils::siValue(target);
        this->read_scalar_gt(key, v, min_exclusive);
        target = utils::length(v);
    }

    void read_length_ge_m(std::string_view key, utils::Length& target, double min_inclusive = 0.0) {
        double v = utils::siValue(target);
        this->read_scalar_ge(key, v, min_inclusive);
        target = utils::length(v);
    }

    void read_area_m2(std::string_view key, utils::Area& target) {
        double v = utils::siValue(target);
        this->read_scalar(key, v);
        target = utils::area(v);
    }

    void read_area_gt_m2(std::string_view key, utils::Area& target, double min_exclusive = 0.0) {
        double v = utils::siValue(target);
        this->read_scalar_gt(key, v, min_exclusive);
        target = utils::area(v);
    }

    void read_area_ge_m2(std::string_view key, utils::Area& target, double min_inclusive = 0.0) {
        double v = utils::siValue(target);
        this->read_scalar_ge(key, v, min_inclusive);
        target = utils::area(v);
    }

    void read_deg_angle(std::string_view key, utils::Angle& target) {
        double v = utils::degValue(target);
        this->read_scalar(key, v);
        target = utils::Angle{utils::degAngle(v)};
    }

    void read_deg_angle_gt(std::string_view key, utils::Angle& target, double min_exclusive = 0.0) {
        double v = utils::degValue(target);
        this->read_scalar_gt(key, v, min_exclusive);
        target = utils::Angle{utils::degAngle(v)};
    }

    void read_deg_angle_ge(std::string_view key, utils::Angle& target, double min_inclusive = 0.0) {
        double v = utils::degValue(target);
        this->read_scalar_ge(key, v, min_inclusive);
        target = utils::Angle{utils::degAngle(v)};
    }

    void read_deg_angle_range(
        std::string_view key,
        utils::Angle& target,
        double min_inclusive,
        double max_inclusive
    ) {
        double v = utils::degValue(target);
        this->read_scalar_range(key, v, min_inclusive, max_inclusive);
        target = utils::Angle{utils::degAngle(v)};
    }

    void read_rad_angle(std::string_view key, utils::Angle& target) {
        double v = utils::siValue(target);
        this->read_scalar(key, v);
        target = utils::angle(v);
    }

    void read_rad_angle_gt(std::string_view key, utils::Angle& target, double min_exclusive = 0.0) {
        double v = utils::siValue(target);
        this->read_scalar_gt(key, v, min_exclusive);
        target = utils::angle(v);
    }

    void read_angular_var_rad2(std::string_view key, utils::AngularVariance& target) {
        double v = utils::siValue(target);
        this->read_scalar(key, v);
        target = utils::angularVariance(v);
    }

    void read_angular_var_gt_rad2(
        std::string_view key,
        utils::AngularVariance& target,
        double min_exclusive = 0.0
    ) {
        double v = utils::siValue(target);
        this->read_scalar_gt(key, v, min_exclusive);
        target = utils::angularVariance(v);
    }

    void read_speed_mps(std::string_view key, utils::Speed& target) {
        double v = utils::siValue(target);
        this->read_scalar(key, v);
        target = utils::speed(v);
    }

    void read_speed_gt_mps(std::string_view key, utils::Speed& target, double min_exclusive = 0.0) {
        double v = utils::siValue(target);
        this->read_scalar_gt(key, v, min_exclusive);
        target = utils::speed(v);
    }

    void read_speed_ge_mps(std::string_view key, utils::Speed& target, double min_inclusive = 0.0) {
        double v = utils::siValue(target);
        this->read_scalar_ge(key, v, min_inclusive);
        target = utils::speed(v);
    }

    void read_accel_gt_mps2(
        std::string_view key,
        utils::Acceleration& target,
        double min_exclusive = 0.0
    ) {
        double v = utils::siValue(target);
        this->read_scalar_gt(key, v, min_exclusive);
        target = utils::acceleration(v);
    }

    void read_accel_ge_mps2(
        std::string_view key,
        utils::Acceleration& target,
        double min_inclusive = 0.0
    ) {
        double v = utils::siValue(target);
        this->read_scalar_ge(key, v, min_inclusive);
        target = utils::acceleration(v);
    }

    void read_ang_speed_gt_radps(
        std::string_view key,
        utils::AngularSpeed& target,
        double min_exclusive = 0.0
    ) {
        double v = utils::siValue(target);
        this->read_scalar_gt(key, v, min_exclusive);
        target = utils::angularSpeed(v);
    }

    void read_ang_speed_ge_radps(
        std::string_view key,
        utils::AngularSpeed& target,
        double min_inclusive = 0.0
    ) {
        double v = utils::siValue(target);
        this->read_scalar_ge(key, v, min_inclusive);
        target = utils::angularSpeed(v);
    }

    void read_ang_accel_ge_radps2(
        std::string_view key,
        utils::AngularAcceleration& target,
        double min_inclusive = 0.0
    ) {
        double v = utils::siValue(target);
        this->read_scalar_ge(key, v, min_inclusive);
        target = utils::angularAcceleration(v);
    }

    void read_curvature_ge_inv_m(
        std::string_view key,
        utils::Curvature& target,
        double min_inclusive = 0.0
    ) {
        double v = utils::siValue(target);
        this->read_scalar_ge(key, v, min_inclusive);
        target = utils::curvature(v);
    }

    void read_duration_gt_s(
        std::string_view key,
        utils::Duration& target,
        double min_exclusive = 0.0
    ) {
        double v = utils::siValue(target);
        this->read_scalar_gt(key, v, min_exclusive);
        target = utils::duration(v);
    }

    void read_duration_ge_s(
        std::string_view key,
        utils::Duration& target,
        double min_inclusive = 0.0
    ) {
        double v = utils::siValue(target);
        this->read_scalar_ge(key, v, min_inclusive);
        target = utils::duration(v);
    }

    template <typename Fn>
    void read_section(std::string_view key, Fn&& fn) {
        const std::string key_str(key);
        this->visited_.insert(key_str);
        const std::string full = this->child_path(key);
        if (!this->node_.IsDefined() || this->node_.IsNull()) {
            if (this->mode_ == ConfigLoadMode::Strict) {
                throw std::runtime_error(
                    std::format("Missing required config section '{}'.", full)
                );
            }
            return;
        }
        const YAML::Node child = this->node_[key_str];
        if (!child.IsDefined() || child.IsNull()) {
            if (this->mode_ == ConfigLoadMode::Strict) {
                throw std::runtime_error(
                    std::format("Missing required config section '{}'.", full)
                );
            }
            return;
        }
        MapReader sub(child, full, this->mode_);
        fn(sub);
        sub.finish();
    }

    // Reads a subsystem section organized into explicit `knobs:` (engineering knobs) and
    // `internal:` (internal algorithmic parameters) sub-sections.
    template <typename KnobsFn, typename InternalFn>
    void read_tiered_section(
        std::string_view key,
        KnobsFn&& knobs_fn,
        InternalFn&& internal_fn
    ) {
        this->read_section(key, [&](MapReader& sec) {
            sec.read_section("knobs", knobs_fn);
            sec.read_section("internal", internal_fn);
        });
    }

    void finish() const {
        if (!this->node_.IsDefined() || this->node_.IsNull() || !this->node_.IsMap()) {
            return;
        }
        for (const auto& kv : this->node_) {
            const std::string key = kv.first.as<std::string>();
            if (!this->visited_.contains(key)) {
                throw std::runtime_error(
                    std::format("Unknown config key '{}'.", this->child_path(key))
                );
            }
        }
    }

private:
    YAML::Node node_;
    std::string path_;
    ConfigLoadMode mode_;
    std::unordered_set<std::string> visited_{};
};

} // namespace config::detail

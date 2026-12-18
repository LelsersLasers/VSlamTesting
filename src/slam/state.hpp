#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <variant>
#include <vector>

#include <Eigen/Core>

#include "geometry/se2.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace slam {

// Typed SE(2) pose variable block ($d = 3$) with manifold yaw wrapping into $(-\pi, \pi]$.
class Pose2dBlock {
public:
    explicit Pose2dBlock(
        const geometry::Pose2d& initial = geometry::Pose2d::identity()
    ) noexcept
        : value_(initial) {}

    [[nodiscard]] static constexpr int32_t tangent_dim() noexcept {
        return 3;
    }

    void apply_increment(Eigen::Ref<const Eigen::VectorXd> delta);

    [[nodiscard]] const geometry::Pose2d& value() const noexcept {
        return this->value_;
    }

    void set_value(const geometry::Pose2d& pose) noexcept {
        this->value_ = pose;
    }

private:
    geometry::Pose2d value_;
};

// Typed 2D Euclidean landmark variable block ($d = 2$) in world coordinates.
class Landmark2dBlock {
public:
    explicit Landmark2dBlock(
        const utils::Position2d& initial = utils::pos2d(0.0, 0.0)
    ) noexcept
        : value_(initial) {}

    [[nodiscard]] static constexpr int32_t tangent_dim() noexcept {
        return 2;
    }

    void apply_increment(Eigen::Ref<const Eigen::VectorXd> delta);

    [[nodiscard]] const utils::Position2d& value() const noexcept {
        return this->value_;
    }

    void set_value(const utils::Position2d& position) noexcept {
        this->value_ = position;
    }

private:
    utils::Position2d value_;
};

// Value-semantic container storing SE(2) pose and 2D landmark blocks inline in sorted VariableId order
// with zero virtual dispatch and zero per-variable heap allocations.
class State {
public:
    using BlockStorage = std::variant<Pose2dBlock, Landmark2dBlock>;

    struct VariableEntry {
        utils::VariableId id{};
        BlockStorage storage{Pose2dBlock{}};

        [[nodiscard]] int32_t tangent_dim() const noexcept {
            return std::holds_alternative<Pose2dBlock>(this->storage)
                ? Pose2dBlock::tangent_dim()
                : Landmark2dBlock::tangent_dim();
        }

        void apply_increment(Eigen::Ref<const Eigen::VectorXd> delta) {
            std::visit([&delta](auto& blk) { blk.apply_increment(delta); }, this->storage);
        }
    };

    State() = default;
    State(const State&) = default;
    State& operator=(const State&) = default;
    State(State&&) noexcept = default;
    State& operator=(State&&) noexcept = default;
    ~State() = default;

    // Pre-allocates contiguous capacity for expected variable blocks.
    void reserve(size_t capacity) {
        this->entries_.reserve(capacity);
    }

    // Copies entries from `other`, reusing existing vector capacity when already large enough.
    void copy_from(const State& other) {
        this->entries_.assign(other.entries_.begin(), other.entries_.end());
    }

    // Removes a variable block by ID, returning true if it existed.
    bool erase(utils::VariableId id) noexcept;

    // Returns true when the state contains a variable with the given ID.
    [[nodiscard]] bool contains(utils::VariableId id) const noexcept;

    // Returns the number of variable blocks in the state.
    [[nodiscard]] size_t size() const noexcept {
        return this->entries_.size();
    }

    // Returns true when no variable blocks are stored.
    [[nodiscard]] bool empty() const noexcept {
        return this->entries_.empty();
    }

    // Removes all stored variable blocks.
    void clear() noexcept {
        this->entries_.clear();
    }

    // Returns the sum of tangent dimensions across all stored variable blocks.
    [[nodiscard]] int32_t total_tangent_dim() const noexcept;

    // Returns the tangent dimension of the variable with the given ID (throws std::out_of_range if absent).
    [[nodiscard]] int32_t tangent_dim(utils::VariableId id) const;

    // Applies a local tangent-space increment $x \leftarrow x \boxplus \boldsymbol{\delta}$ to a variable by ID.
    void apply_increment(utils::VariableId id, Eigen::Ref<const Eigen::VectorXd> delta);

    // Typed accessors for SE(2) poses and 2D landmarks.
    void set_pose(utils::VariableId id, const geometry::Pose2d& pose);
    [[nodiscard]] const geometry::Pose2d& pose(utils::VariableId id) const;

    void set_landmark(utils::VariableId id, const utils::Position2d& position);
    [[nodiscard]] const utils::Position2d& landmark(utils::VariableId id) const;

    // Provides ordered iteration over stored VariableEntry items in ascending VariableId order.
    [[nodiscard]] std::span<const VariableEntry> entries() const noexcept {
        return this->entries_;
    }

    [[nodiscard]] std::span<VariableEntry> mutable_entries() noexcept {
        return this->entries_;
    }

private:
    template <typename Self>
    [[nodiscard]] auto* find_entry(this Self&& self, utils::VariableId id) noexcept {
        const auto it = std::ranges::lower_bound(
            self.entries_,
            id,
            {},
            &VariableEntry::id
        );
        if (it == self.entries_.end() || it->id != id) {
            return static_cast<decltype(&(*it))>(nullptr);
        }
        return &(*it);
    }

    std::vector<VariableEntry> entries_{};
};

} // namespace slam

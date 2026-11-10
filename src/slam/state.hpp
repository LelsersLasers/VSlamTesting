#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <variant>
#include <vector>

#include <Eigen/Core>

#include "geometry/frames.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace slam {

// Abstract manifold variable block storing an optimization variable and defining its tangent-space retraction.
// Separating storage representation from tangent_dim() keeps the solver extensible to SE(3) poses and 3D landmarks.
class StateBlock {
public:
    virtual ~StateBlock() = default;

    // Returns the dimension of the local tangent space $T_x \mathcal{M}$.
    [[nodiscard]] virtual int32_t tangent_dim() const noexcept = 0;

    // Applies a local tangent-space increment $x \leftarrow x \boxplus \boldsymbol{\delta}$.
    virtual void apply_increment(Eigen::Ref<const Eigen::VectorXd> delta) = 0;

    // Deep-copies this state block for trial optimization steps and numerical differentiation.
    [[nodiscard]] virtual std::unique_ptr<StateBlock> clone() const = 0;
};

// Typed SE(2) pose variable block ($d = 3$) with manifold yaw wrapping into $(-\pi, \pi]$.
class Pose2dBlock final : public StateBlock {
public:
    explicit Pose2dBlock(
        const geometry::Pose2d& initial = geometry::Pose2d::identity()
    ) noexcept
        : value_(initial) {}

    [[nodiscard]] int32_t tangent_dim() const noexcept override {
        return 3;
    }

    void apply_increment(Eigen::Ref<const Eigen::VectorXd> delta) override;

    [[nodiscard]] std::unique_ptr<StateBlock> clone() const override {
        return std::make_unique<Pose2dBlock>(this->value_);
    }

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
class Landmark2dBlock final : public StateBlock {
public:
    explicit Landmark2dBlock(
        const utils::Position2d& initial = utils::pos2d(0.0, 0.0)
    ) noexcept
        : value_(initial) {}

    [[nodiscard]] int32_t tangent_dim() const noexcept override {
        return 2;
    }

    void apply_increment(Eigen::Ref<const Eigen::VectorXd> delta) override;

    [[nodiscard]] std::unique_ptr<StateBlock> clone() const override {
        return std::make_unique<Landmark2dBlock>(this->value_);
    }

    [[nodiscard]] const utils::Position2d& value() const noexcept {
        return this->value_;
    }

    void set_value(const utils::Position2d& position) noexcept {
        this->value_ = position;
    }

private:
    utils::Position2d value_;
};

// Value-semantic container owning typed optimization variable blocks in sorted VariableId order.
// Common SE(2) pose and 2D landmark blocks are stored inline without per-variable heap allocations,
// while arbitrary polymorphic StateBlock subclasses remain supported via unique_ptr<StateBlock>.
class State {
public:
    using BlockStorage = std::variant<
        Pose2dBlock,
        Landmark2dBlock,
        std::unique_ptr<StateBlock>
    >;

    struct VariableEntry {
        utils::VariableId id{};
        BlockStorage storage{Pose2dBlock{}};

        VariableEntry() = default;
        VariableEntry(utils::VariableId var_id, BlockStorage blk_storage) noexcept;
        VariableEntry(const VariableEntry& other);
        VariableEntry& operator=(const VariableEntry& other);
        VariableEntry(VariableEntry&&) noexcept = default;
        VariableEntry& operator=(VariableEntry&&) noexcept = default;
        ~VariableEntry() = default;

        [[nodiscard]] const StateBlock& block() const noexcept;
        [[nodiscard]] StateBlock& block() noexcept;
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

    // Inserts or replaces a polymorphic StateBlock at the given VariableId.
    void insert(utils::VariableId id, std::unique_ptr<StateBlock> block);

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

    // Accesses an untyped StateBlock by ID (throws std::out_of_range if absent).
    [[nodiscard]] const StateBlock& block(utils::VariableId id) const;
    [[nodiscard]] StateBlock& block(utils::VariableId id);

    // Accesses a concrete typed StateBlock subclass by ID.
    template <std::derived_from<StateBlock> BlockT>
    [[nodiscard]] const BlockT& at(utils::VariableId id) const {
        if constexpr (std::same_as<BlockT, Pose2dBlock>) {
            return this->pose_block(id);
        } else if constexpr (std::same_as<BlockT, Landmark2dBlock>) {
            return this->landmark_block(id);
        } else {
            const auto* typed = dynamic_cast<const BlockT*>(&this->block(id));
            if (typed == nullptr) {
                throw std::logic_error("VariableId requested with mismatched StateBlock type");
            }
            return *typed;
        }
    }

    template <std::derived_from<StateBlock> BlockT>
    [[nodiscard]] BlockT& at(utils::VariableId id) {
        if constexpr (std::same_as<BlockT, Pose2dBlock>) {
            return this->pose_block(id);
        } else if constexpr (std::same_as<BlockT, Landmark2dBlock>) {
            return this->landmark_block(id);
        } else {
            auto* typed = dynamic_cast<BlockT*>(&this->block(id));
            if (typed == nullptr) {
                throw std::logic_error("VariableId requested with mismatched StateBlock type");
            }
            return *typed;
        }
    }

    // Zero-dynamic_cast helpers for SE(2) poses and 2D landmarks.
    void set_pose(utils::VariableId id, const geometry::Pose2d& pose);
    [[nodiscard]] const geometry::Pose2d& pose(utils::VariableId id) const;

    void set_landmark(utils::VariableId id, const utils::Position2d& position);
    [[nodiscard]] const utils::Position2d& landmark(utils::VariableId id) const;

    // Provides ordered read-only iteration over stored VariableEntry items in ascending VariableId order.
    [[nodiscard]] std::span<const VariableEntry> entries() const noexcept {
        return this->entries_;
    }

private:
    [[nodiscard]] const VariableEntry* find_entry(utils::VariableId id) const noexcept;
    [[nodiscard]] VariableEntry* find_entry(utils::VariableId id) noexcept;
    [[nodiscard]] const Pose2dBlock& pose_block(utils::VariableId id) const;
    [[nodiscard]] Pose2dBlock& pose_block(utils::VariableId id);
    [[nodiscard]] const Landmark2dBlock& landmark_block(utils::VariableId id) const;
    [[nodiscard]] Landmark2dBlock& landmark_block(utils::VariableId id);

    std::vector<VariableEntry> entries_{};
};

} // namespace slam

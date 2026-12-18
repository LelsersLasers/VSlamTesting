#include "slam/state.hpp"

#include <algorithm>
#include <utility>

namespace slam {

void Pose2dBlock::apply_increment(Eigen::Ref<const Eigen::VectorXd> delta) {
    if (delta.size() != 3) {
        throw std::invalid_argument("Pose2dBlock increment must have dimension 3");
    }
    const Eigen::Vector3d step(delta(0), delta(1), delta(2));
    this->value_ = this->value_.plus(step);
}

void Landmark2dBlock::apply_increment(Eigen::Ref<const Eigen::VectorXd> delta) {
    if (delta.size() != 2) {
        throw std::invalid_argument("Landmark2dBlock increment must have dimension 2");
    }
    const Eigen::Vector2d updated_m =
        utils::siValue(this->value_) + Eigen::Vector2d(delta(0), delta(1));
    this->value_ = utils::pos2d(updated_m);
}

bool State::erase(utils::VariableId id) noexcept {
    const auto it = std::ranges::lower_bound(this->entries_, id, {}, &VariableEntry::id);
    if (it == this->entries_.end() || it->id != id) {
        return false;
    }
    this->entries_.erase(it);
    return true;
}

bool State::contains(utils::VariableId id) const noexcept {
    return this->find_entry(id) != nullptr;
}

int32_t State::total_tangent_dim() const noexcept {
    int32_t total = 0;
    for (const VariableEntry& entry : this->entries_) {
        total += entry.tangent_dim();
    }
    return total;
}

int32_t State::tangent_dim(utils::VariableId id) const {
    const VariableEntry* entry = this->find_entry(id);
    if (entry == nullptr) {
        throw std::out_of_range("VariableId not found in State");
    }
    return entry->tangent_dim();
}

void State::apply_increment(utils::VariableId id, Eigen::Ref<const Eigen::VectorXd> delta) {
    VariableEntry* entry = this->find_entry(id);
    if (entry == nullptr) {
        throw std::out_of_range("VariableId not found in State");
    }
    entry->apply_increment(delta);
}

void State::set_pose(utils::VariableId id, const geometry::Pose2d& pose) {
    if (!id.is_valid()) {
        throw std::invalid_argument("Cannot insert invalid VariableId into State");
    }
    const auto it = std::ranges::lower_bound(this->entries_, id, {}, &VariableEntry::id);
    if (it != this->entries_.end() && it->id == id) {
        if (auto* existing = std::get_if<Pose2dBlock>(&it->storage)) {
            existing->set_value(pose);
            return;
        }
        it->storage = Pose2dBlock(pose);
        return;
    }
    this->entries_.emplace(it, VariableEntry{.id = id, .storage = Pose2dBlock(pose)});
}

const geometry::Pose2d& State::pose(utils::VariableId id) const {
    const VariableEntry* entry = this->find_entry(id);
    if (entry == nullptr) {
        throw std::out_of_range("VariableId not found in State");
    }
    const auto* blk = std::get_if<Pose2dBlock>(&entry->storage);
    if (blk == nullptr) {
        throw std::logic_error("VariableId requested with mismatched variable type (expected Pose2d)");
    }
    return blk->value();
}

void State::set_landmark(utils::VariableId id, const utils::Position2d& position) {
    if (!id.is_valid()) {
        throw std::invalid_argument("Cannot insert invalid VariableId into State");
    }
    const auto it = std::ranges::lower_bound(this->entries_, id, {}, &VariableEntry::id);
    if (it != this->entries_.end() && it->id == id) {
        if (auto* existing = std::get_if<Landmark2dBlock>(&it->storage)) {
            existing->set_value(position);
            return;
        }
        it->storage = Landmark2dBlock(position);
        return;
    }
    this->entries_.emplace(it, VariableEntry{.id = id, .storage = Landmark2dBlock(position)});
}

const utils::Position2d& State::landmark(utils::VariableId id) const {
    const VariableEntry* entry = this->find_entry(id);
    if (entry == nullptr) {
        throw std::out_of_range("VariableId not found in State");
    }
    const auto* blk = std::get_if<Landmark2dBlock>(&entry->storage);
    if (blk == nullptr) {
        throw std::logic_error("VariableId requested with mismatched variable type (expected Landmark2d)");
    }
    return blk->value();
}

} // namespace slam

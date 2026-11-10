#include "slam/state.hpp"

#include <algorithm>
#include <utility>

namespace slam {

namespace {

[[nodiscard]] State::BlockStorage clone_block_storage(const State::BlockStorage& storage) {
    if (const auto* pose_blk = std::get_if<Pose2dBlock>(&storage)) {
        return *pose_blk;
    }
    if (const auto* lm_blk = std::get_if<Landmark2dBlock>(&storage)) {
        return *lm_blk;
    }
    const auto& custom_ptr = std::get<std::unique_ptr<StateBlock>>(storage);
    return custom_ptr->clone();
}

} // namespace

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

State::VariableEntry::VariableEntry(
    utils::VariableId var_id,
    BlockStorage blk_storage
) noexcept
    : id(var_id),
      storage(std::move(blk_storage)) {}

State::VariableEntry::VariableEntry(const VariableEntry& other)
    : id(other.id),
      storage(clone_block_storage(other.storage)) {}

State::VariableEntry& State::VariableEntry::operator=(const VariableEntry& other) {
    if (this == &other) {
        return *this;
    }
    this->id = other.id;
    this->storage = clone_block_storage(other.storage);
    return *this;
}

const StateBlock& State::VariableEntry::block() const noexcept {
    if (const auto* pose_blk = std::get_if<Pose2dBlock>(&this->storage)) {
        return *pose_blk;
    }
    if (const auto* lm_blk = std::get_if<Landmark2dBlock>(&this->storage)) {
        return *lm_blk;
    }
    return *std::get<std::unique_ptr<StateBlock>>(this->storage);
}

StateBlock& State::VariableEntry::block() noexcept {
    if (auto* pose_blk = std::get_if<Pose2dBlock>(&this->storage)) {
        return *pose_blk;
    }
    if (auto* lm_blk = std::get_if<Landmark2dBlock>(&this->storage)) {
        return *lm_blk;
    }
    return *std::get<std::unique_ptr<StateBlock>>(this->storage);
}

const State::VariableEntry* State::find_entry(utils::VariableId id) const noexcept {
    const auto it = std::ranges::lower_bound(
        this->entries_,
        id,
        {},
        &VariableEntry::id
    );
    if (it == this->entries_.end() || it->id != id) {
        return nullptr;
    }
    return &(*it);
}

State::VariableEntry* State::find_entry(utils::VariableId id) noexcept {
    const auto it = std::ranges::lower_bound(
        this->entries_,
        id,
        {},
        &VariableEntry::id
    );
    if (it == this->entries_.end() || it->id != id) {
        return nullptr;
    }
    return &(*it);
}

void State::insert(utils::VariableId id, std::unique_ptr<StateBlock> block) {
    if (!id.is_valid()) {
        throw std::invalid_argument("Cannot insert invalid VariableId into State");
    }
    if (block == nullptr) {
        throw std::invalid_argument("Cannot insert null StateBlock into State");
    }

    BlockStorage packed{Pose2dBlock{}};
    if (const auto* pose_ptr = dynamic_cast<const Pose2dBlock*>(block.get())) {
        packed = *pose_ptr;
    } else if (const auto* lm_ptr = dynamic_cast<const Landmark2dBlock*>(block.get())) {
        packed = *lm_ptr;
    } else {
        packed = std::move(block);
    }

    const auto it = std::ranges::lower_bound(this->entries_, id, {}, &VariableEntry::id);
    if (it != this->entries_.end() && it->id == id) {
        it->storage = std::move(packed);
        return;
    }
    this->entries_.emplace(it, id, std::move(packed));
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
        total += entry.block().tangent_dim();
    }
    return total;
}

const StateBlock& State::block(utils::VariableId id) const {
    const VariableEntry* entry = this->find_entry(id);
    if (entry == nullptr) {
        throw std::out_of_range("VariableId not found in State");
    }
    return entry->block();
}

StateBlock& State::block(utils::VariableId id) {
    VariableEntry* entry = this->find_entry(id);
    if (entry == nullptr) {
        throw std::out_of_range("VariableId not found in State");
    }
    return entry->block();
}

const Pose2dBlock& State::pose_block(utils::VariableId id) const {
    const VariableEntry* entry = this->find_entry(id);
    if (entry == nullptr) {
        throw std::out_of_range("VariableId not found in State");
    }
    const auto* blk = std::get_if<Pose2dBlock>(&entry->storage);
    if (blk == nullptr) {
        throw std::logic_error("VariableId requested with mismatched StateBlock type");
    }
    return *blk;
}

Pose2dBlock& State::pose_block(utils::VariableId id) {
    VariableEntry* entry = this->find_entry(id);
    if (entry == nullptr) {
        throw std::out_of_range("VariableId not found in State");
    }
    auto* blk = std::get_if<Pose2dBlock>(&entry->storage);
    if (blk == nullptr) {
        throw std::logic_error("VariableId requested with mismatched StateBlock type");
    }
    return *blk;
}

const Landmark2dBlock& State::landmark_block(utils::VariableId id) const {
    const VariableEntry* entry = this->find_entry(id);
    if (entry == nullptr) {
        throw std::out_of_range("VariableId not found in State");
    }
    const auto* blk = std::get_if<Landmark2dBlock>(&entry->storage);
    if (blk == nullptr) {
        throw std::logic_error("VariableId requested with mismatched StateBlock type");
    }
    return *blk;
}

Landmark2dBlock& State::landmark_block(utils::VariableId id) {
    VariableEntry* entry = this->find_entry(id);
    if (entry == nullptr) {
        throw std::out_of_range("VariableId not found in State");
    }
    auto* blk = std::get_if<Landmark2dBlock>(&entry->storage);
    if (blk == nullptr) {
        throw std::logic_error("VariableId requested with mismatched StateBlock type");
    }
    return *blk;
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
    this->entries_.emplace(it, id, Pose2dBlock(pose));
}

const geometry::Pose2d& State::pose(utils::VariableId id) const {
    return this->pose_block(id).value();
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
    this->entries_.emplace(it, id, Landmark2dBlock(position));
}

const utils::Position2d& State::landmark(utils::VariableId id) const {
    return this->landmark_block(id).value();
}

} // namespace slam

#include "slam/state.hpp"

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

State::State(const State& other) {
    for (const auto& [id, blk] : other.blocks_) {
        this->blocks_.emplace(id, blk->clone());
    }
}

State& State::operator=(const State& other) {
    if (this == &other) {
        return *this;
    }
    State copy(other);
    std::swap(this->blocks_, copy.blocks_);
    return *this;
}

void State::insert(utils::VariableId id, std::unique_ptr<StateBlock> block) {
    if (!id.is_valid()) {
        throw std::invalid_argument("Cannot insert invalid VariableId into State");
    }
    if (block == nullptr) {
        throw std::invalid_argument("Cannot insert null StateBlock into State");
    }
    this->blocks_.insert_or_assign(id, std::move(block));
}

bool State::erase(utils::VariableId id) noexcept {
    return this->blocks_.erase(id) > 0;
}

bool State::contains(utils::VariableId id) const noexcept {
    return this->blocks_.contains(id);
}

int32_t State::total_tangent_dim() const noexcept {
    int32_t total = 0;
    for (const auto& [id, blk] : this->blocks_) {
        (void)id;
        total += blk->tangent_dim();
    }
    return total;
}

const StateBlock& State::block(utils::VariableId id) const {
    const auto it = this->blocks_.find(id);
    if (it == this->blocks_.end()) {
        throw std::out_of_range("VariableId not found in State");
    }
    return *it->second;
}

StateBlock& State::block(utils::VariableId id) {
    const auto it = this->blocks_.find(id);
    if (it == this->blocks_.end()) {
        throw std::out_of_range("VariableId not found in State");
    }
    return *it->second;
}

void State::set_pose(utils::VariableId id, const geometry::Pose2d& pose) {
    const auto it = this->blocks_.find(id);
    if (it != this->blocks_.end()) {
        if (auto* existing = dynamic_cast<Pose2dBlock*>(it->second.get())) {
            existing->set_value(pose);
            return;
        }
    }
    this->insert(id, std::make_unique<Pose2dBlock>(pose));
}

const geometry::Pose2d& State::pose(utils::VariableId id) const {
    return this->at<Pose2dBlock>(id).value();
}

void State::set_landmark(utils::VariableId id, const utils::Position2d& position) {
    const auto it = this->blocks_.find(id);
    if (it != this->blocks_.end()) {
        if (auto* existing = dynamic_cast<Landmark2dBlock*>(it->second.get())) {
            existing->set_value(position);
            return;
        }
    }
    this->insert(id, std::make_unique<Landmark2dBlock>(position));
}

const utils::Position2d& State::landmark(utils::VariableId id) const {
    return this->at<Landmark2dBlock>(id).value();
}

} // namespace slam

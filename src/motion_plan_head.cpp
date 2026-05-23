#include "motion_plan_head.h"

namespace diver {

MotionPlanHeadImpl::MotionPlanHeadImpl(const Config& config) 
    : config_(config) {
    
    int embed_dims = config_.get<int>("embed_dims", 256);
    num_modes_ = config_.get<int>("num_modes", 6);
    future_steps_ = config_.get<int>("future_steps", 12);
    
    motion_head_ = register_module("motion_head", 
        torch::nn::Linear(embed_dims, future_steps_ * 2));
    
    plan_head_ = register_module("plan_head", 
        torch::nn::Linear(embed_dims, future_steps_ * 2));
}

void MotionPlanHeadImpl::init_weights() {
    torch::nn::init::xavier_uniform_(motion_head_->weight);
    torch::nn::init::xavier_uniform_(plan_head_->weight);
}

std::tuple<Tensor, Tensor, Tensor, Tensor> MotionPlanHeadImpl::forward(
    const Tensor& det_output,
    const Tensor& map_output,
    const TensorList& feature_maps,
    const MetaData& metas) {
    
    Tensor combined = det_output;
    if (map_output.defined()) {
        combined = combined + map_output;
    }
    
    Tensor motion_output = motion_head_(combined);
    Tensor planning_output = plan_head_(combined);
    
    Tensor topk_idx = torch::zeros({1, num_modes_}, torch::kInt64);
    Tensor alpha = torch::ones({1, num_modes_});
    
    return std::make_tuple(motion_output, planning_output, topk_idx, alpha);
}

std::unordered_map<std::string, Tensor> MotionPlanHeadImpl::loss(
    const Tensor& motion_output,
    const Tensor& planning_output,
    const MetaData& metas,
    const Tensor& topk_idx,
    const Tensor& alpha) {
    
    std::unordered_map<std::string, Tensor> losses;
    
    losses["loss_motion"] = torch::nn::functional::l1_loss(
        motion_output, torch::zeros_like(motion_output));
    
    losses["loss_planning"] = torch::nn::functional::l1_loss(
        planning_output, torch::zeros_like(planning_output));
    
    return losses;
}

std::pair<MotionResult, PlanningResult> MotionPlanHeadImpl::post_process(
    const Tensor& det_output,
    const Tensor& motion_output,
    const Tensor& planning_output,
    const MetaData& metas) {
    
    MotionResult motion_result;
    PlanningResult planning_result;
    
    motion_result.trajectories = motion_output.reshape(
        {1, num_modes_, future_steps_, 2});
    motion_result.scores = torch::ones({1, num_modes_});
    
    planning_result.trajectory = planning_output.reshape({1, future_steps_, 2});
    planning_result.score = torch::ones({1});
    planning_result.topk_indices = torch::zeros({1, num_modes_}, torch::kInt64);
    
    return std::make_pair(motion_result, planning_result);
}

}

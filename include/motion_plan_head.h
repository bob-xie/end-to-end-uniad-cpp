#pragma once

#include <torch/torch.h>
#include "common.h"

namespace diver {

class MotionPlanHeadImpl : public torch::nn::Module {
public:
    MotionPlanHeadImpl(const Config& config);
    
    std::tuple<Tensor, Tensor, Tensor, Tensor> forward(
        const Tensor& det_output,
        const Tensor& map_output,
        const TensorList& feature_maps,
        const MetaData& metas);
    
    std::unordered_map<std::string, Tensor> loss(
        const Tensor& motion_output,
        const Tensor& planning_output,
        const MetaData& metas,
        const Tensor& topk_idx,
        const Tensor& alpha);
    
    std::pair<MotionResult, PlanningResult> post_process(
        const Tensor& det_output,
        const Tensor& motion_output,
        const Tensor& planning_output,
        const MetaData& metas);
    
    void init_weights();
    
private:
    Config config_;
    torch::nn::Linear motion_head_{nullptr};
    torch::nn::Linear plan_head_{nullptr};
    int num_modes_;
    int future_steps_;
};

TORCH_MODULE(MotionPlanHead);

}

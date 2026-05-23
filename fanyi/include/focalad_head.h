#pragma once

#include <torch/torch.h>
#include "common.h"
#include "instance_bank.h"
#include <memory>

namespace diver {

class DetectionHead;
class MapHead;
class MotionPlanHead;

struct ModelOutputs {
    Tensor det_output;
    Tensor map_output;
    Tensor motion_output;
    Tensor planning_output;
    Tensor topk_idx;
    Tensor alpha;
};

class FocalADHeadImpl : public torch::nn::Module {
public:
    FocalADHeadImpl(const Config& config);
    
    ModelOutputs forward(const TensorList& feature_maps, const MetaData& metas);
    
    std::unordered_map<std::string, Tensor> loss(const ModelOutputs& model_outs, 
                                                  const MetaData& metas);
    
    ModelOutput post_process(const ModelOutputs& model_outs, const MetaData& metas);
    
    void init_weights();
    
private:
    Config task_config_;
    std::shared_ptr<DetectionHead> det_head_;
    std::shared_ptr<MapHead> map_head_;
    std::shared_ptr<MotionPlanHead> motion_plan_head_;
};

TORCH_MODULE(FocalADHead);

}

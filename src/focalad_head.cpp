#include "focalad_head.h"
#include <torch/torch.h>

namespace diver {

FocalADHeadImpl::FocalADHeadImpl(const Config& config) 
    : task_config_(config) {
    
    if (task_config_.get<bool>("with_det", true)) {
        det_head_ = std::make_shared<DetectionHead>(config);
        register_module("det_head", det_head_);
    }
    
    if (task_config_.get<bool>("with_map", true)) {
        map_head_ = std::make_shared<MapHead>(config);
        register_module("map_head", map_head_);
    }
    
    if (task_config_.get<bool>("with_motion_plan", true)) {
        motion_plan_head_ = std::make_shared<MotionPlanHead>(config);
        register_module("motion_plan_head", motion_plan_head_);
    }
}

void FocalADHeadImpl::init_weights() {
    if (det_head_) {
        det_head_->init_weights();
    }
    if (map_head_) {
        map_head_->init_weights();
    }
    if (motion_plan_head_) {
        motion_plan_head_->init_weights();
    }
}

ModelOutputs FocalADHeadImpl::forward(const TensorList& feature_maps, 
                                       const MetaData& metas) {
    ModelOutputs outputs;
    
    if (det_head_) {
        outputs.det_output = det_head_->forward(feature_maps, metas);
    }
    
    if (map_head_) {
        outputs.map_output = map_head_->forward(feature_maps, metas);
    }
    
    if (motion_plan_head_) {
        auto [motion_out, plan_out, topk, alpha] = 
            motion_plan_head_->forward(
                outputs.det_output, 
                outputs.map_output, 
                feature_maps, 
                metas
            );
        outputs.motion_output = motion_out;
        outputs.planning_output = plan_out;
        outputs.topk_idx = topk;
        outputs.alpha = alpha;
    }
    
    return outputs;
}

std::unordered_map<std::string, Tensor> FocalADHeadImpl::loss(
    const ModelOutputs& model_outs, const MetaData& metas) {
    
    std::unordered_map<std::string, Tensor> losses;
    
    if (det_head_) {
        auto det_losses = det_head_->loss(model_outs.det_output, metas);
        losses.insert(det_losses.begin(), det_losses.end());
    }
    
    if (map_head_) {
        auto map_losses = map_head_->loss(model_outs.map_output, metas);
        losses.insert(map_losses.begin(), map_losses.end());
    }
    
    if (motion_plan_head_) {
        auto motion_losses = motion_plan_head_->loss(
            model_outs.motion_output, 
            model_outs.planning_output, 
            metas,
            model_outs.topk_idx,
            model_outs.alpha
        );
        losses.insert(motion_losses.begin(), motion_losses.end());
    }
    
    return losses;
}

ModelOutput FocalADHeadImpl::post_process(const ModelOutputs& model_outs, 
                                          const MetaData& metas) {
    ModelOutput result;
    int batch_size = 1;
    
    if (det_head_) {
        result.detection = det_head_->post_process(model_outs.det_output);
        batch_size = result.detection.boxes_3d.size(0);
    }
    
    if (map_head_) {
        result.map = map_head_->post_process(model_outs.map_output);
        batch_size = result.map.vectors.size(0);
    }
    
    if (motion_plan_head_) {
        auto [motion_result, planning_result] = 
            motion_plan_head_->post_process(
                model_outs.det_output,
                model_outs.motion_output,
                model_outs.planning_output,
                metas
            );
        result.motion = motion_result;
        result.planning = planning_result;
    }
    
    return result;
}

}

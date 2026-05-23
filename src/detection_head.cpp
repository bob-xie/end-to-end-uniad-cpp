#include "detection_head.h"

namespace diver {

DetectionHeadImpl::DetectionHeadImpl(const Config& config) 
    : config_(config) {
    
    int num_classes = config_.get<int>("num_classes", 10);
    int embed_dims = config_.get<int>("embed_dims", 256);
    int num_anchor = config_.get<int>("num_anchor", 900);
    
    std::string anchor_path = config_.get<std::string>("anchor_path", "");
    
    instance_bank_ = register_module("instance_bank", 
        InstanceBank(num_anchor, embed_dims, anchor_path));
    
    cls_head_ = register_module("cls_head", 
        torch::nn::Linear(embed_dims, num_classes));
    
    reg_head_ = register_module("reg_head", 
        torch::nn::Linear(embed_dims, 10));
}

void DetectionHeadImpl::init_weights() {
    torch::nn::init::xavier_uniform_(cls_head_->weight);
    torch::nn::init::xavier_uniform_(reg_head_->weight);
    instance_bank_->init_weight();
}

Tensor DetectionHeadImpl::forward(const TensorList& feature_maps, 
                                   const MetaData& metas) {
    int batch_size = feature_maps[0].size(0);
    
    auto [instance_feature, anchor, cached_feature, cached_anchor, time_interval] = 
        instance_bank_->get(batch_size, metas);
    
    Tensor output = instance_feature;
    
    for (const auto& feat : feature_maps) {
        output = torch::matmul(output, feat.flatten(2));
    }
    
    return output;
}

std::unordered_map<std::string, Tensor> DetectionHeadImpl::loss(
    const Tensor& output, const MetaData& metas) {
    
    std::unordered_map<std::string, Tensor> losses;
    
    Tensor cls_pred = cls_head_(output);
    Tensor reg_pred = reg_head_(output);
    
    losses["loss_cls"] = torch::nn::functional::cross_entropy(
        cls_pred, torch::zeros({cls_pred.size(0), cls_pred.size(1)}, 
                               torch::kLong).to(cls_pred.device()));
    
    losses["loss_reg"] = torch::nn::functional::l1_loss(
        reg_pred, torch::zeros_like(reg_pred));
    
    return losses;
}

DetectionResult DetectionHeadImpl::post_process(const Tensor& output) {
    DetectionResult result;
    
    Tensor cls_pred = cls_head_(output);
    Tensor reg_pred = reg_head_(output);
    
    auto [scores, labels] = torch::max(cls_pred, -1);
    scores = torch::sigmoid(scores);
    
    result.boxes_3d = reg_pred;
    result.scores_3d = scores;
    result.labels_3d = labels;
    
    return result;
}

}

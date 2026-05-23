#include "map_head.h"

namespace diver {

MapHeadImpl::MapHeadImpl(const Config& config) 
    : config_(config) {
    
    int num_classes = config_.get<int>("num_map_classes", 3);
    int embed_dims = config_.get<int>("embed_dims", 256);
    
    cls_head_ = register_module("cls_head", 
        torch::nn::Linear(embed_dims, num_classes));
    
    reg_head_ = register_module("reg_head", 
        torch::nn::Linear(embed_dims, 20));
}

void MapHeadImpl::init_weights() {
    torch::nn::init::xavier_uniform_(cls_head_->weight);
    torch::nn::init::xavier_uniform_(reg_head_->weight);
}

Tensor MapHeadImpl::forward(const TensorList& feature_maps, 
                            const MetaData& metas) {
    Tensor output = feature_maps[0].mean({0, 1, 3, 4});
    output = output.unsqueeze(0).unsqueeze(0);
    return output;
}

std::unordered_map<std::string, Tensor> MapHeadImpl::loss(
    const Tensor& output, const MetaData& metas) {
    
    std::unordered_map<std::string, Tensor> losses;
    
    Tensor cls_pred = cls_head_(output);
    Tensor reg_pred = reg_head_(output);
    
    losses["loss_map_cls"] = torch::nn::functional::cross_entropy(
        cls_pred, torch::zeros({cls_pred.size(0), cls_pred.size(1)}, 
                               torch::kLong).to(cls_pred.device()));
    
    losses["loss_map_reg"] = torch::nn::functional::l1_loss(
        reg_pred, torch::zeros_like(reg_pred));
    
    return losses;
}

MapResult MapHeadImpl::post_process(const Tensor& output) {
    MapResult result;
    
    Tensor cls_pred = cls_head_(output);
    Tensor reg_pred = reg_head_(output);
    
    auto [scores, labels] = torch::max(cls_pred, -1);
    scores = torch::sigmoid(scores);
    
    result.vectors = reg_pred;
    result.scores = scores;
    result.labels = labels;
    
    return result;
}

}

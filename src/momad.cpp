#include "momad.h"
#include "focalad_head.h"
#include <torch/torch.h>

namespace diver {

MomADImpl::MomADImpl(const Config& config) {
    use_grid_mask_ = config.get<bool>("use_grid_mask", true);
    use_deformable_func_ = config.get<bool>("use_deformable_func", false);
    freeze_backbone_ = config.get<bool>("freeze_backbone", false);
    freeze_neck_ = config.get<bool>("freeze_neck", false);
    freeze_perception_ = config.get<bool>("freeze_perception", false);
    
    if (use_grid_mask_) {
        grid_mask_ = register_module("grid_mask", 
            GridMask(true, true, 1, false, 0.5, 1, 0.7));
    }
    
    head_ = std::make_shared<FocalADHead>(config);
    register_module("head", head_);
}

void MomADImpl::init_weights() {
    for (auto& param : parameters()) {
        if (param.dim() > 1) {
            torch::nn::init::xavier_uniform_(param);
        }
    }
}

std::pair<TensorList, Tensor> MomADImpl::extract_feat(const Tensor& img, 
                                                       bool return_depth,
                                                       const MetaData& metas) {
    int64_t bs = img.size(0);
    int64_t num_cams = 1;
    Tensor img_flat = img;
    
    if (img.dim() == 5) {
        num_cams = img.size(1);
        img_flat = img.flatten(0, 1);
    }
    
    if (use_grid_mask_) {
        img_flat = grid_mask_(img_flat);
    }
    
    TensorList feature_maps;
    if (img_backbone_) {
        feature_maps = img_backbone_->forward(img_flat).toTensorList();
    }
    
    if (img_neck_) {
        feature_maps = img_neck_->forward(feature_maps).toTensorList();
    }
    
    for (size_t i = 0; i < feature_maps.size(); ++i) {
        feature_maps[i] = feature_maps[i].reshape(
            {bs, num_cams, feature_maps[i].size(1), 
             feature_maps[i].size(2), feature_maps[i].size(3)});
    }
    
    Tensor depths;
    if (return_depth) {
        depths = Tensor();
    }
    
    return std::make_pair(feature_maps, depths);
}

Tensor MomADImpl::forward(const Tensor& img, const MetaData& metas) {
    if (is_training()) {
        auto losses = forward_train(img, metas);
        Tensor total_loss = torch::tensor(0.0, img.options());
        for (const auto& pair : losses) {
            total_loss = total_loss + pair.second;
        }
        return total_loss;
    } else {
        auto output = forward_test(img, metas);
        return torch::tensor(0.0, img.options());
    }
}

std::unordered_map<std::string, Tensor> MomADImpl::forward_train(
    const Tensor& img, const MetaData& metas) {
    
    auto [feature_maps, depths] = extract_feat(img, true, metas);
    
    auto model_outs = head_->forward(feature_maps, metas);
    auto losses = head_->loss(model_outs, metas);
    
    return losses;
}

ModelOutput MomADImpl::forward_test(const Tensor& img, const MetaData& metas) {
    return simple_test(img, metas);
}

ModelOutput MomADImpl::simple_test(const Tensor& img, const MetaData& metas) {
    auto [feature_maps, depths] = extract_feat(img, false, metas);
    auto model_outs = head_->forward(feature_maps, metas);
    auto results = head_->post_process(model_outs, metas);
    return results;
}

}

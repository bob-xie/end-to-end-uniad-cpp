#pragma once

#include <torch/torch.h>
#include "common.h"
#include "grid_mask.h"
#include <memory>

namespace diver {

class FocalADHead;

class MomADImpl : public torch::nn::Module {
public:
    MomADImpl(const Config& config);
    
    std::pair<TensorList, Tensor> extract_feat(const Tensor& img, 
                                                bool return_depth = false,
                                                const MetaData& metas = MetaData());
    
    Tensor forward(const Tensor& img, const MetaData& metas);
    std::unordered_map<std::string, Tensor> forward_train(const Tensor& img, 
                                                           const MetaData& metas);
    ModelOutput forward_test(const Tensor& img, const MetaData& metas);
    ModelOutput simple_test(const Tensor& img, const MetaData& metas);
    
    void init_weights();
    
private:
    torch::nn::Sequential img_backbone_{nullptr};
    torch::nn::Sequential img_neck_{nullptr};
    std::shared_ptr<FocalADHead> head_{nullptr};
    GridMask grid_mask_{nullptr};
    
    bool use_grid_mask_;
    bool use_deformable_func_;
    bool freeze_backbone_;
    bool freeze_neck_;
    bool freeze_perception_;
};

TORCH_MODULE(MomAD);

}

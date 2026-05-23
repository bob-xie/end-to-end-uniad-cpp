#pragma once

#include <torch/torch.h>
#include "common.h"

namespace diver {

class MapHeadImpl : public torch::nn::Module {
public:
    MapHeadImpl(const Config& config);
    
    Tensor forward(const TensorList& feature_maps, const MetaData& metas);
    
    std::unordered_map<std::string, Tensor> loss(const Tensor& output, 
                                                  const MetaData& metas);
    
    MapResult post_process(const Tensor& output);
    
    void init_weights();
    
private:
    Config config_;
    torch::nn::Linear cls_head_{nullptr};
    torch::nn::Linear reg_head_{nullptr};
};

TORCH_MODULE(MapHead);

}

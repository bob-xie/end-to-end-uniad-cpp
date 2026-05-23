#pragma once

#include <torch/torch.h>
#include "common.h"
#include "instance_bank.h"

namespace diver {

class DetectionHeadImpl : public torch::nn::Module {
public:
    DetectionHeadImpl(const Config& config);
    
    Tensor forward(const TensorList& feature_maps, const MetaData& metas);
    
    std::unordered_map<std::string, Tensor> loss(const Tensor& output, 
                                                  const MetaData& metas);
    
    DetectionResult post_process(const Tensor& output);
    
    void init_weights();
    
    InstanceBank instance_bank() const { return instance_bank_; }
    
private:
    Config config_;
    InstanceBank instance_bank_{nullptr};
    torch::nn::Linear cls_head_{nullptr};
    torch::nn::Linear reg_head_{nullptr};
};

TORCH_MODULE(DetectionHead);

}

#pragma once

#include <torch/torch.h>
#include <vector>
#include "common.h"

namespace diver {

std::tuple<Tensor, std::vector<Tensor>> topk(const Tensor& confidence, int k, 
                                              const std::vector<Tensor>& inputs);

class InstanceBankImpl : public torch::nn::Module {
public:
    InstanceBankImpl(int num_anchor, int embed_dims, 
                     const std::string& anchor_path,
                     int num_temp_instances = 0,
                     float default_time_interval = 0.5,
                     float confidence_decay = 0.6,
                     bool anchor_grad = true,
                     bool feat_grad = true,
                     float max_time_interval = 2.0);
    
    void init_weight();
    void reset();
    
    std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor> 
    get(int batch_size, const MetaData& metas);
    
    std::tuple<Tensor, Tensor> 
    update(const Tensor& instance_feature, const Tensor& anchor, 
           const Tensor& confidence);
    
    void cache(const Tensor& instance_feature, const Tensor& anchor, 
               const Tensor& confidence, const MetaData& metas);
    
    Tensor get_instance_id(const Tensor& confidence, float threshold = 0.5);
    
private:
    int embed_dims_;
    int num_temp_instances_;
    float default_time_interval_;
    float confidence_decay_;
    float max_time_interval_;
    int num_anchor_;
    
    Tensor anchor_;
    Tensor anchor_init_;
    Tensor instance_feature_;
    
    Tensor cached_feature_;
    Tensor cached_anchor_;
    MetaData metas_;
    Tensor mask_;
    Tensor confidence_;
    Tensor temp_confidence_;
    Tensor instance_id_;
    int64_t prev_id_;
};

TORCH_MODULE(InstanceBank);

}

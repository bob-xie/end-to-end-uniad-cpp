#include "instance_bank.h"
#include <torch/torch.h>
#include <fstream>
#include <sstream>

namespace diver {

std::tuple<Tensor, std::vector<Tensor>> topk(const Tensor& confidence, int k, 
                                              const std::vector<Tensor>& inputs) {
    int64_t bs = confidence.size(0);
    int64_t N = confidence.size(1);
    
    auto topk_result = torch::topk(confidence, k, 1);
    Tensor conf_values = std::get<0>(topk_result);
    Tensor indices = std::get<1>(topk_result);
    
    indices = (indices + torch::arange(bs, indices.options()) * N).reshape({-1});
    
    std::vector<Tensor> outputs;
    for (const auto& input : inputs) {
        auto flat_input = input.flatten(0, 1);
        auto selected = flat_input.index_select(0, indices).reshape({bs, k, -1});
        outputs.push_back(selected);
    }
    
    return std::make_tuple(conf_values, outputs);
}

InstanceBankImpl::InstanceBankImpl(int num_anchor, int embed_dims, 
                                   const std::string& anchor_path,
                                   int num_temp_instances,
                                   float default_time_interval,
                                   float confidence_decay,
                                   bool anchor_grad,
                                   bool feat_grad,
                                   float max_time_interval)
    : embed_dims_(embed_dims),
      num_temp_instances_(num_temp_instances),
      default_time_interval_(default_time_interval),
      confidence_decay_(confidence_decay),
      max_time_interval_(max_time_interval),
      num_anchor_(num_anchor),
      prev_id_(0) {
    
    std::vector<float> anchor_data;
    std::ifstream file(anchor_path);
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream iss(line);
        float val;
        while (iss >> val) {
            anchor_data.push_back(val);
        }
    }
    
    int total_anchors = anchor_data.size() / 2;
    num_anchor_ = std::min(total_anchors, num_anchor);
    
    Tensor anchor_tensor = torch::from_blob(anchor_data.data(), 
                                            {total_anchors, 2}, torch::kFloat32);
    anchor_tensor = anchor_tensor.slice(0, 0, num_anchor_);
    
    anchor_ = register_parameter("anchor", anchor_tensor, anchor_grad);
    anchor_init_ = anchor_tensor.clone();
    
    instance_feature_ = register_parameter("instance_feature", 
                                           torch::zeros({num_anchor_, embed_dims_}), 
                                           feat_grad);
    
    reset();
}

void InstanceBankImpl::init_weight() {
    anchor_.data().copy_(anchor_init_);
    if (instance_feature_.requires_grad()) {
        torch::nn::init::xavier_uniform_(instance_feature_);
    }
}

void InstanceBankImpl::reset() {
    cached_feature_ = Tensor();
    cached_anchor_ = Tensor();
    mask_ = Tensor();
    confidence_ = Tensor();
    temp_confidence_ = Tensor();
    instance_id_ = Tensor();
    prev_id_ = 0;
}

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor> 
InstanceBankImpl::get(int batch_size, const MetaData& metas) {
    Tensor instance_feature = instance_feature_.unsqueeze(0).expand({batch_size, -1, -1});
    Tensor anchor = anchor_.unsqueeze(0).expand({batch_size, -1, -1});
    
    Tensor time_interval;
    
    if (cached_anchor_.defined() && batch_size == cached_anchor_.size(0)) {
        Tensor history_time = metas_.timestamp;
        time_interval = metas.timestamp - history_time;
        time_interval = time_interval.to(instance_feature.dtype());
        
        mask_ = (time_interval.abs() <= max_time_interval_);
        
        time_interval = torch::where(
            (time_interval != 0) & mask_,
            time_interval,
            torch::full_like(time_interval, default_time_interval_)
        );
    } else {
        reset();
        time_interval = torch::full({batch_size}, default_time_interval_, 
                                    instance_feature.options());
    }
    
    return std::make_tuple(instance_feature, anchor, 
                          cached_feature_, cached_anchor_, time_interval);
}

std::tuple<Tensor, Tensor> 
InstanceBankImpl::update(const Tensor& instance_feature, const Tensor& anchor, 
                         const Tensor& confidence) {
    if (!cached_feature_.defined()) {
        return std::make_tuple(instance_feature, anchor);
    }
    
    int num_dn = 0;
    Tensor dn_instance_feature, dn_anchor;
    Tensor updated_feature = instance_feature;
    Tensor updated_anchor = anchor;
    Tensor updated_confidence = confidence;
    
    if (instance_feature.size(1) > num_anchor_) {
        num_dn = instance_feature.size(1) - num_anchor_;
        dn_instance_feature = instance_feature.slice(1, -num_dn);
        dn_anchor = anchor.slice(1, -num_dn);
        updated_feature = instance_feature.slice(1, 0, num_anchor_);
        updated_anchor = anchor.slice(1, 0, num_anchor_);
        updated_confidence = confidence.slice(1, 0, num_anchor_);
    }
    
    int N = num_anchor_ - num_temp_instances_;
    auto conf_max = std::get<0>(confidence.max(-1));
    
    std::vector<Tensor> inputs = {updated_feature, updated_anchor};
    auto [conf_values, outputs] = topk(conf_max, N, inputs);
    Tensor selected_feature = outputs[0];
    Tensor selected_anchor = outputs[1];
    
    selected_feature = torch::cat({cached_feature_, selected_feature}, 1);
    selected_anchor = torch::cat({cached_anchor_, selected_anchor}, 1);
    
    updated_feature = torch::where(mask_.unsqueeze(1).unsqueeze(2), 
                                   selected_feature, updated_feature);
    updated_anchor = torch::where(mask_.unsqueeze(1).unsqueeze(2), 
                                  selected_anchor, updated_anchor);
    
    if (num_dn > 0) {
        updated_feature = torch::cat({updated_feature, dn_instance_feature}, 1);
        updated_anchor = torch::cat({updated_anchor, dn_anchor}, 1);
    }
    
    return std::make_tuple(updated_feature, updated_anchor);
}

void InstanceBankImpl::cache(const Tensor& instance_feature, const Tensor& anchor, 
                             const Tensor& confidence, const MetaData& metas) {
    if (num_temp_instances_ <= 0) {
        return;
    }
    
    metas_ = metas;
    Tensor conf = confidence.detach().max(-1);
    conf = torch::sigmoid(std::get<0>(conf));
    
    if (confidence_.defined()) {
        conf.slice(1, 0, num_temp_instances_) = torch::maximum(
            confidence_ * confidence_decay_,
            conf.slice(1, 0, num_temp_instances_)
        );
    }
    
    temp_confidence_ = conf;
    
    std::vector<Tensor> inputs = {instance_feature.detach(), anchor.detach()};
    auto [conf_values, outputs] = topk(conf, num_temp_instances_, inputs);
    
    confidence_ = conf_values;
    cached_feature_ = outputs[0];
    cached_anchor_ = outputs[1];
}

Tensor InstanceBankImpl::get_instance_id(const Tensor& confidence, float threshold) {
    auto conf = torch::sigmoid(std::get<0>(confidence.detach().max(-1)));
    Tensor instance_id = torch::full_like(conf, -1, torch::kInt64);
    
    if (instance_id_.defined() && instance_id_.size(0) == instance_id.size(0)) {
        instance_id.slice(1, 0, instance_id_.size(1)) = instance_id_;
    }
    
    Tensor mask = instance_id < 0;
    if (threshold > 0) {
        mask = mask & (conf >= threshold);
    }
    
    int64_t num_new_instance = mask.sum().item<int64_t>();
    Tensor new_ids = torch::arange(num_new_instance, instance_id.options()) + prev_id_;
    
    auto mask_indices = torch::nonzero(mask);
    instance_id.index_put_({mask_indices}, new_ids);
    
    prev_id_ += num_new_instance;
    
    return instance_id;
}

}

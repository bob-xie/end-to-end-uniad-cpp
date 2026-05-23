#pragma once

#include <torch/torch.h>
#include <vector>
#include <string>
#include <memory>
#include <unordered_map>
#include <any>

namespace diver {

using Tensor = torch::Tensor;
using TensorList = torch::TensorList;
using Device = torch::Device;
using Dtype = torch::Dtype;

struct Config {
    std::unordered_map<std::string, std::any> data;
    
    template<typename T>
    T get(const std::string& key, const T& default_value = T()) const {
        auto it = data.find(key);
        if (it != data.end()) {
            try {
                return std::any_cast<T>(it->second);
            } catch (const std::bad_any_cast&) {
                return default_value;
            }
        }
        return default_value;
    }
    
    template<typename T>
    void set(const std::string& key, const T& value) {
        data[key] = value;
    }
};

struct MetaData {
    std::vector<Tensor> img_metas;
    Tensor timestamp;
    Tensor T_global;
    Tensor T_global_inv;
    std::vector<std::unordered_map<std::string, Tensor>> img_meta_list;
};

struct DetectionResult {
    Tensor boxes_3d;
    Tensor scores_3d;
    Tensor labels_3d;
    Tensor instance_id;
};

struct MapResult {
    Tensor vectors;
    Tensor scores;
    Tensor labels;
};

struct MotionResult {
    Tensor trajectories;
    Tensor scores;
};

struct PlanningResult {
    Tensor trajectory;
    Tensor score;
    Tensor topk_indices;
};

struct ModelOutput {
    DetectionResult detection;
    MapResult map;
    MotionResult motion;
    PlanningResult planning;
};

}

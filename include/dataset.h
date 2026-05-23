#pragma once

#include <torch/torch.h>
#include <string>
#include <vector>
#include <unordered_map>
#include "common.h"

namespace diver {

struct DataSample {
    std::vector<std::string> img_paths;
    std::vector<std::string> depth_paths;
    MetaData metas;
    Tensor gt_boxes_3d;
    Tensor gt_labels_3d;
    Tensor gt_maps;
    Tensor gt_trajectories;
};

class NuScenesDataset : public torch::data::Dataset<NuScenesDataset> {
public:
    NuScenesDataset(const std::string& data_root, 
                    const std::string& ann_file,
                    bool test_mode = false);
    
    torch::data::Example<> get(size_t index) override;
    
    torch::optional<size_t> size() const override;
    
    const std::vector<std::string>& classes() const { return classes_; }
    
private:
    std::string data_root_;
    std::string ann_file_;
    bool test_mode_;
    std::vector<DataSample> samples_;
    std::vector<std::string> classes_;
    
    void load_annotations();
    DataSample load_sample(size_t index);
    Tensor load_image(const std::string& path);
    Tensor load_depth(const std::string& path);
};

class B2DDataset : public torch::data::Dataset<B2DDataset> {
public:
    B2DDataset(const std::string& data_root,
               const std::string& ann_file,
               bool test_mode = false);
    
    torch::data::Example<> get(size_t index) override;
    torch::optional<size_t> size() const override;
    
private:
    std::string data_root_;
    std::string ann_file_;
    bool test_mode_;
    std::vector<DataSample> samples_;
    
    void load_annotations();
};

}

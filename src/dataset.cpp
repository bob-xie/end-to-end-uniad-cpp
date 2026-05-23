#include "dataset.h"
#include <fstream>
#include <sstream>
#include <opencv2/opencv.hpp>

namespace diver {

NuScenesDataset::NuScenesDataset(const std::string& data_root,
                                 const std::string& ann_file,
                                 bool test_mode)
    : data_root_(data_root), ann_file_(ann_file), test_mode_(test_mode) {
    
    classes_ = {"car", "truck", "trailer", "bus", "construction_vehicle",
                "bicycle", "motorcycle", "pedestrian", "traffic_cone", "barrier"};
    
    load_annotations();
}

void NuScenesDataset::load_annotations() {
    std::ifstream file(ann_file_);
    std::string line;
    
    while (std::getline(file, line)) {
        std::istringstream iss(line);
        DataSample sample;
        
        std::string token;
        while (std::getline(iss, token, ',')) {
            sample.img_paths.push_back(data_root_ + "/" + token);
        }
        
        samples_.push_back(sample);
    }
}

torch::data::Example<> NuScenesDataset::get(size_t index) {
    DataSample sample = load_sample(index);
    
    std::vector<Tensor> images;
    for (const auto& path : sample.img_paths) {
        images.push_back(load_image(path));
    }
    
    Tensor img_tensor = torch::stack(images);
    
    return {img_tensor, torch::tensor(static_cast<int64_t>(index))};
}

torch::optional<size_t> NuScenesDataset::size() const {
    return samples_.size();
}

DataSample NuScenesDataset::load_sample(size_t index) {
    return samples_[index];
}

Tensor NuScenesDataset::load_image(const std::string& path) {
    cv::Mat img = cv::imread(path);
    cv::cvtColor(img, img, cv::COLOR_BGR2RGB);
    
    img.convertTo(img, CV_32F, 1.0 / 255.0);
    
    std::vector<int64_t> shape = {img.rows, img.cols, img.channels()};
    Tensor tensor = torch::from_blob(img.data, shape, torch::kFloat32).clone();
    
    tensor = tensor.permute({2, 0, 1});
    
    return tensor;
}

Tensor NuScenesDataset::load_depth(const std::string& path) {
    cv::Mat depth = cv::imread(path, cv::IMREAD_ANYCOLOR | cv::IMREAD_ANYDEPTH);
    
    std::vector<int64_t> shape = {depth.rows, depth.cols};
    Tensor tensor = torch::from_blob(depth.data, shape, torch::kFloat32).clone();
    
    return tensor;
}

B2DDataset::B2DDataset(const std::string& data_root,
                       const std::string& ann_file,
                       bool test_mode)
    : data_root_(data_root), ann_file_(ann_file), test_mode_(test_mode) {
    load_annotations();
}

void B2DDataset::load_annotations() {
    std::ifstream file(ann_file_);
    std::string line;
    
    while (std::getline(file, line)) {
        DataSample sample;
        samples_.push_back(sample);
    }
}

torch::data::Example<> B2DDataset::get(size_t index) {
    Tensor dummy = torch::zeros({3, 224, 224});
    return {dummy, torch::tensor(static_cast<int64_t>(index))};
}

torch::optional<size_t> B2DDataset::size() const {
    return samples_.size();
}

}

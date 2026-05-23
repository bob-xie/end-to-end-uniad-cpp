#include <torch/torch.h>
#include <iostream>
#include <string>
#include <memory>
#include <fstream>
#include <chrono>

#include "momad.h"
#include "dataset.h"
#include "common.h"

using namespace diver;

class Tester {
public:
    Tester(MomAD model, const Config& config)
        : model_(model), config_(config) {
    }
    
    void test(std::shared_ptr<NuScenesDataset> test_dataset,
              const std::string& output_file) {
        
        model_->eval();
        torch::NoGradGuard no_grad;
        
        auto test_loader = torch::data::make_data_loader(
            *test_dataset,
            torch::data::DataLoaderOptions().batch_size(1).workers(2)
        );
        
        std::ofstream out_file(output_file);
        out_file << "sample_id,boxes_3d,scores_3d,labels_3d\n";
        
        int sample_id = 0;
        
        for (auto& batch : *test_loader) {
            auto images = batch.data;
            MetaData metas;
            
            auto start = std::chrono::steady_clock::now();
            auto results = model_->forward_test(images, metas);
            auto end = std::chrono::steady_clock::now();
            
            auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
                end - start).count();
            
            std::cout << "Sample " << sample_id 
                      << ", Inference time: " << duration << "ms" << std::endl;
            
            out_file << sample_id << ",";
            
            if (results.detection.boxes_3d.defined()) {
                out_file << results.detection.boxes_3d.sizes() << ",";
                out_file << results.detection.scores_3d.item<float>() << ",";
                out_file << results.detection.labels_3d.item<int64_t>();
            }
            
            out_file << "\n";
            sample_id++;
        }
        
        out_file.close();
        std::cout << "Results saved to " << output_file << std::endl;
    }
    
    void evaluate(std::shared_ptr<NuScenesDataset> test_dataset) {
        std::cout << "Running evaluation..." << std::endl;
        
        model_->eval();
        torch::NoGradGuard no_grad;
        
        int total_samples = 0;
        int correct_detections = 0;
        float total_iou = 0.0;
        
        auto test_loader = torch::data::make_data_loader(
            *test_dataset,
            torch::data::DataLoaderOptions().batch_size(1).workers(2)
        );
        
        for (auto& batch : *test_loader) {
            auto images = batch.data;
            MetaData metas;
            
            auto results = model_->forward_test(images, metas);
            
            total_samples++;
        }
        
        std::cout << "Evaluation completed" << std::endl;
        std::cout << "Total samples: " << total_samples << std::endl;
    }
    
private:
    MomAD model_;
    Config config_;
};

int main(int argc, char* argv[]) {
    std::cout << "DIVER Testing in C++" << std::endl;
    
    if (argc < 3) {
        std::cout << "Usage: " << argv[0] << " <checkpoint> <output_file>" << std::endl;
        return 1;
    }
    
    std::string checkpoint = argv[1];
    std::string output_file = argv[2];
    
    Config config;
    config.set<int>("embed_dims", 256);
    config.set<int>("num_anchor", 900);
    config.set<int>("num_classes", 10);
    
    MomAD model(config);
    
    try {
        torch::load(model, checkpoint);
        std::cout << "Loaded model from " << checkpoint << std::endl;
    } catch (const c10::Error& e) {
        std::cout << "Warning: Could not load checkpoint, using random weights" << std::endl;
    }
    
    if (torch::cuda::is_available()) {
        model->to(torch::kCUDA);
        std::cout << "Using CUDA" << std::endl;
    } else {
        std::cout << "Using CPU" << std::endl;
    }
    
    std::string data_root = "/path/to/nuscenes";
    std::string ann_file = "/path/to/annotations.txt";
    
    auto test_dataset = std::make_shared<NuScenesDataset>(data_root, ann_file, true);
    
    Tester tester(model, config);
    tester.test(test_dataset, output_file);
    
    std::cout << "Testing completed!" << std::endl;
    
    return 0;
}

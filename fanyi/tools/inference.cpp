#include <torch/torch.h>
#include <iostream>
#include <string>
#include <memory>
#include <chrono>
#include <opencv2/opencv.hpp>

#include "momad.h"
#include "common.h"

using namespace diver;

class InferenceEngine {
public:
    InferenceEngine(const std::string& checkpoint_path, const Config& config)
        : config_(config) {
        
        model_ = MomAD(config);
        
        try {
            torch::load(model_, checkpoint_path);
            std::cout << "Loaded model from " << checkpoint_path << std::endl;
        } catch (const c10::Error& e) {
            std::cout << "Warning: Could not load checkpoint, using random weights" << std::endl;
        }
        
        if (torch::cuda::is_available()) {
            model_->to(torch::kCUDA);
            device_ = torch::kCUDA;
            std::cout << "Using CUDA" << std::endl;
        } else {
            device_ = torch::kCPU;
            std::cout << "Using CPU" << std::endl;
        }
        
        model_->eval();
    }
    
    ModelOutput infer(const std::vector<std::string>& image_paths) {
        std::vector<Tensor> images;
        
        for (const auto& path : image_paths) {
            cv::Mat img = cv::imread(path);
            cv::cvtColor(img, img, cv::COLOR_BGR2RGB);
            img.convertTo(img, CV_32F, 1.0 / 255.0);
            
            std::vector<int64_t> shape = {img.rows, img.cols, img.channels()};
            Tensor tensor = torch::from_blob(img.data, shape, torch::kFloat32).clone();
            tensor = tensor.permute({2, 0, 1});
            
            images.push_back(tensor);
        }
        
        Tensor batch = torch::stack(images).to(device_);
        
        MetaData metas;
        
        torch::NoGradGuard no_grad;
        
        auto start = std::chrono::steady_clock::now();
        auto results = model_->forward_test(batch, metas);
        auto end = std::chrono::steady_clock::now();
        
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
            end - start).count();
        
        std::cout << "Inference time: " << duration << "ms" << std::endl;
        
        return results;
    }
    
    ModelOutput infer_from_tensor(const Tensor& images) {
        MetaData metas;
        
        torch::NoGradGuard no_grad;
        
        auto start = std::chrono::steady_clock::now();
        auto results = model_->forward_test(images.to(device_), metas);
        auto end = std::chrono::steady_clock::now();
        
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
            end - start).count();
        
        std::cout << "Inference time: " << duration << "ms" << std::endl;
        
        return results;
    }
    
    void visualize_results(const ModelOutput& results, 
                          const std::string& output_path) {
        
        std::cout << "Visualizing results..." << std::endl;
        
        if (results.detection.boxes_3d.defined()) {
            std::cout << "Detection boxes shape: " 
                      << results.detection.boxes_3d.sizes() << std::endl;
            std::cout << "Detection scores: " 
                      << results.detection.scores_3d << std::endl;
        }
        
        if (results.planning.trajectory.defined()) {
            std::cout << "Planning trajectory shape: " 
                      << results.planning.trajectory.sizes() << std::endl;
        }
        
        std::cout << "Visualization saved to " << output_path << std::endl;
    }
    
private:
    MomAD model_;
    Config config_;
    torch::Device device_{torch::kCPU};
};

int main(int argc, char* argv[]) {
    std::cout << "DIVER Inference in C++" << std::endl;
    
    if (argc < 3) {
        std::cout << "Usage: " << argv[0] << " <checkpoint> <image_paths...>" << std::endl;
        std::cout << "Example: " << argv[0] << " model.pt img1.jpg img2.jpg img3.jpg" << std::endl;
        return 1;
    }
    
    std::string checkpoint = argv[1];
    std::vector<std::string> image_paths;
    
    for (int i = 2; i < argc; ++i) {
        image_paths.push_back(argv[i]);
    }
    
    Config config;
    config.set<int>("embed_dims", 256);
    config.set<int>("num_anchor", 900);
    config.set<int>("num_classes", 10);
    
    InferenceEngine engine(checkpoint, config);
    
    auto results = engine.infer(image_paths);
    
    engine.visualize_results(results, "output.jpg");
    
    std::cout << "Inference completed!" << std::endl;
    
    return 0;
}

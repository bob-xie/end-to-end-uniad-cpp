#include <torch/torch.h>
#include <iostream>
#include <string>
#include <memory>
#include <chrono>
#include <fstream>

#include "momad.h"
#include "dataset.h"
#include "common.h"

using namespace diver;

class Trainer {
public:
    Trainer(MomAD model, 
            const Config& config,
            const std::string& work_dir)
        : model_(model), config_(config), work_dir_(work_dir) {
        
        learning_rate_ = config_.get<float>("lr", 1e-4);
        weight_decay_ = config_.get<float>("weight_decay", 1e-4);
        max_epochs_ = config_.get<int>("max_epochs", 100);
        batch_size_ = config_.get<int>("batch_size", 2);
        
        optimizer_ = std::make_shared<torch::optim::Adam>(
            model_->parameters(),
            torch::optim::AdamOptions(learning_rate_).weight_decay(weight_decay_)
        );
        
        std::filesystem::create_directories(work_dir_);
    }
    
    void train(std::shared_ptr<NuScenesDataset> train_dataset,
               std::shared_ptr<NuScenesDataset> val_dataset = nullptr) {
        
        auto train_loader = torch::data::make_data_loader(
            *train_dataset,
            torch::data::DataLoaderOptions().batch_size(batch_size_).workers(4)
        );
        
        std::ofstream log_file(work_dir_ + "/train_log.txt");
        
        for (int epoch = 0; epoch < max_epochs_; ++epoch) {
            model_->train();
            float epoch_loss = 0.0;
            int batch_count = 0;
            
            auto start_time = std::chrono::steady_clock::now();
            
            for (auto& batch : *train_loader) {
                auto images = batch.data;
                auto targets = batch.target;
                
                optimizer_->zero_grad();
                
                MetaData metas;
                auto losses = model_->forward_train(images, metas);
                
                Tensor total_loss = torch::tensor(0.0, images.options());
                for (const auto& pair : losses) {
                    total_loss = total_loss + pair.second;
                    log_file << pair.first << ": " << pair.second.item<float>() << " ";
                }
                
                total_loss.backward();
                optimizer_->step();
                
                epoch_loss += total_loss.item<float>();
                batch_count++;
                
                if (batch_count % 10 == 0) {
                    std::cout << "Epoch [" << epoch << "/" << max_epochs_ 
                              << "], Batch [" << batch_count 
                              << "], Loss: " << total_loss.item<float>() << std::endl;
                }
            }
            
            auto end_time = std::chrono::steady_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::seconds>(
                end_time - start_time).count();
            
            float avg_loss = epoch_loss / batch_count;
            std::cout << "Epoch [" << epoch << "/" << max_epochs_ 
                      << "], Average Loss: " << avg_loss 
                      << ", Time: " << duration << "s" << std::endl;
            
            log_file << "Epoch " << epoch << " Avg Loss: " << avg_loss << std::endl;
            
            if (val_dataset && (epoch + 1) % 5 == 0) {
                validate(val_dataset);
            }
            
            if ((epoch + 1) % 10 == 0) {
                save_checkpoint(epoch);
            }
        }
        
        log_file.close();
    }
    
    void validate(std::shared_ptr<NuScenesDataset> val_dataset) {
        model_->eval();
        torch::NoGradGuard no_grad;
        
        auto val_loader = torch::data::make_data_loader(
            *val_dataset,
            torch::data::DataLoaderOptions().batch_size(batch_size_).workers(2)
        );
        
        float total_loss = 0.0;
        int count = 0;
        
        for (auto& batch : *val_loader) {
            auto images = batch.data;
            MetaData metas;
            
            auto losses = model_->forward_train(images, metas);
            
            Tensor total = torch::tensor(0.0, images.options());
            for (const auto& pair : losses) {
                total = total + pair.second;
            }
            
            total_loss += total.item<float>();
            count++;
        }
        
        std::cout << "Validation Loss: " << total_loss / count << std::endl;
    }
    
    void save_checkpoint(int epoch) {
        std::string path = work_dir_ + "/checkpoint_epoch_" + std::to_string(epoch) + ".pt";
        torch::save(model_, path);
        std::cout << "Saved checkpoint to " << path << std::endl;
    }
    
private:
    MomAD model_;
    Config config_;
    std::string work_dir_;
    
    float learning_rate_;
    float weight_decay_;
    int max_epochs_;
    int batch_size_;
    
    std::shared_ptr<torch::optim::Optimizer> optimizer_;
};

int main(int argc, char* argv[]) {
    std::cout << "DIVER Training in C++" << std::endl;
    
    if (argc < 3) {
        std::cout << "Usage: " << argv[0] << " <config_file> <work_dir>" << std::endl;
        return 1;
    }
    
    std::string config_file = argv[1];
    std::string work_dir = argv[2];
    
    Config config;
    config.set<int>("max_epochs", 100);
    config.set<float>("lr", 1e-4);
    config.set<int>("batch_size", 2);
    config.set<int>("embed_dims", 256);
    config.set<int>("num_anchor", 900);
    config.set<int>("num_classes", 10);
    
    MomAD model(config);
    model->init_weights();
    
    if (torch::cuda::is_available()) {
        model->to(torch::kCUDA);
        std::cout << "Using CUDA" << std::endl;
    } else {
        std::cout << "Using CPU" << std::endl;
    }
    
    std::string data_root = "/path/to/nuscenes";
    std::string ann_file = "/path/to/annotations.txt";
    
    auto train_dataset = std::make_shared<NuScenesDataset>(data_root, ann_file, false);
    
    Trainer trainer(model, config, work_dir);
    trainer.train(train_dataset);
    
    std::cout << "Training completed!" << std::endl;
    
    return 0;
}

#pragma once

#include <torch/torch.h>
#include <vector>
#include <string>
#include "common.h"

namespace diver {

class MetricsCalculator {
public:
    static float calculate_l2_distance(const Tensor& pred, const Tensor& gt);
    static float calculate_collision_rate(const Tensor& trajectory, 
                                          const Tensor& obstacles);
    static float calculate_diversity(const Tensor& trajectories);
    
    struct EvaluationMetrics {
        float l2_1s;
        float l2_2s;
        float l2_3s;
        float l2_avg;
        float collision_1s;
        float collision_2s;
        float collision_3s;
        float collision_avg;
        float diversity;
    };
    
    static EvaluationMetrics evaluate(const Tensor& predictions, 
                                      const Tensor& ground_truth,
                                      const Tensor& obstacles);
};

class Visualization {
public:
    static void draw_boxes_on_image(const Tensor& image, 
                                    const Tensor& boxes,
                                    const std::string& output_path);
    
    static void draw_trajectory_on_bev(const Tensor& trajectory,
                                       const Tensor& map,
                                       const std::string& output_path);
    
    static void draw_multi_modal_trajectories(const Tensor& trajectories,
                                              const Tensor& scores,
                                              const std::string& output_path);
};

class Logger {
public:
    Logger(const std::string& log_file);
    void log(const std::string& message);
    void log_metrics(const std::string& phase, 
                     const std::unordered_map<std::string, float>& metrics);
    
private:
    std::ofstream log_file_;
};

}

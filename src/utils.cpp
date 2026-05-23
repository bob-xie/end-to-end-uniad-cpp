#include "utils.h"
#include <opencv2/opencv.hpp>
#include <fstream>

namespace diver {

float MetricsCalculator::calculate_l2_distance(const Tensor& pred, const Tensor& gt) {
    Tensor diff = pred - gt;
    Tensor squared = diff.pow(2);
    Tensor sum = squared.sum();
    return std::sqrt(sum.item<float>());
}

float MetricsCalculator::calculate_collision_rate(const Tensor& trajectory, 
                                                   const Tensor& obstacles) {
    int collision_count = 0;
    int total_points = trajectory.size(0);
    
    for (int i = 0; i < total_points; ++i) {
        Tensor point = trajectory[i];
        
        for (int j = 0; j < obstacles.size(0); ++j) {
            Tensor obstacle = obstacles[j];
            float dist = (point - obstacle.slice(0, 0, 2)).norm().item<float>();
            
            if (dist < 1.0) {
                collision_count++;
                break;
            }
        }
    }
    
    return static_cast<float>(collision_count) / total_points;
}

float MetricsCalculator::calculate_diversity(const Tensor& trajectories) {
    int num_modes = trajectories.size(0);
    float total_diversity = 0.0;
    int count = 0;
    
    for (int i = 0; i < num_modes; ++i) {
        for (int j = i + 1; j < num_modes; ++j) {
            Tensor diff = trajectories[i] - trajectories[j];
            float dist = diff.norm().item<float>();
            total_diversity += dist;
            count++;
        }
    }
    
    return count > 0 ? total_diversity / count : 0.0;
}

MetricsCalculator::EvaluationMetrics MetricsCalculator::evaluate(
    const Tensor& predictions, 
    const Tensor& ground_truth,
    const Tensor& obstacles) {
    
    EvaluationMetrics metrics;
    
    int num_steps = predictions.size(1);
    int steps_1s = std::min(2, num_steps);
    int steps_2s = std::min(4, num_steps);
    int steps_3s = std::min(6, num_steps);
    
    metrics.l2_1s = calculate_l2_distance(
        predictions.slice(1, 0, steps_1s),
        ground_truth.slice(1, 0, steps_1s)
    );
    
    metrics.l2_2s = calculate_l2_distance(
        predictions.slice(1, 0, steps_2s),
        ground_truth.slice(1, 0, steps_2s)
    );
    
    metrics.l2_3s = calculate_l2_distance(
        predictions.slice(1, 0, steps_3s),
        ground_truth.slice(1, 0, steps_3s)
    );
    
    metrics.l2_avg = (metrics.l2_1s + metrics.l2_2s + metrics.l2_3s) / 3.0;
    
    metrics.collision_1s = calculate_collision_rate(
        predictions.slice(1, 0, steps_1s), obstacles
    );
    metrics.collision_2s = calculate_collision_rate(
        predictions.slice(1, 0, steps_2s), obstacles
    );
    metrics.collision_3s = calculate_collision_rate(
        predictions.slice(1, 0, steps_3s), obstacles
    );
    metrics.collision_avg = (metrics.collision_1s + metrics.collision_2s + 
                             metrics.collision_3s) / 3.0;
    
    metrics.diversity = calculate_diversity(predictions);
    
    return metrics;
}

void Visualization::draw_boxes_on_image(const Tensor& image, 
                                        const Tensor& boxes,
                                        const std::string& output_path) {
    int h = image.size(1);
    int w = image.size(2);
    
    cv::Mat img(h, w, CV_32FC3);
    std::memcpy(img.data, image.data_ptr(), sizeof(float) * h * w * 3);
    
    cv::Mat img_uint8;
    img.convertTo(img_uint8, CV_8U, 255.0);
    cv::cvtColor(img_uint8, img_uint8, cv::COLOR_RGB2BGR);
    
    for (int i = 0; i < boxes.size(0); ++i) {
        int x1 = static_cast<int>(boxes[i][0].item<float>());
        int y1 = static_cast<int>(boxes[i][1].item<float>());
        int x2 = static_cast<int>(boxes[i][2].item<float>());
        int y2 = static_cast<int>(boxes[i][3].item<float>());
        
        cv::rectangle(img_uint8, cv::Point(x1, y1), cv::Point(x2, y2), 
                     cv::Scalar(0, 255, 0), 2);
    }
    
    cv::imwrite(output_path, img_uint8);
}

void Visualization::draw_trajectory_on_bev(const Tensor& trajectory,
                                           const Tensor& map,
                                           const std::string& output_path) {
    int size = 800;
    cv::Mat bev(size, size, CV_8UC3, cv::Scalar(0, 0, 0));
    
    float scale = 10.0;
    int center_x = size / 2;
    int center_y = size / 2;
    
    for (int i = 0; i < trajectory.size(0) - 1; ++i) {
        float x1 = trajectory[i][0].item<float>() * scale + center_x;
        float y1 = trajectory[i][1].item<float>() * scale + center_y;
        float x2 = trajectory[i + 1][0].item<float>() * scale + center_x;
        float y2 = trajectory[i + 1][1].item<float>() * scale + center_y;
        
        cv::line(bev, cv::Point(x1, y1), cv::Point(x2, y2), 
                cv::Scalar(0, 255, 255), 3);
    }
    
    cv::imwrite(output_path, bev);
}

void Visualization::draw_multi_modal_trajectories(const Tensor& trajectories,
                                                  const Tensor& scores,
                                                  const std::string& output_path) {
    int size = 800;
    cv::Mat img(size, size, CV_8UC3, cv::Scalar(0, 0, 0));
    
    float scale = 10.0;
    int center_x = size / 2;
    int center_y = size / 2;
    
    std::vector<cv::Scalar> colors = {
        cv::Scalar(255, 0, 0),
        cv::Scalar(0, 255, 0),
        cv::Scalar(0, 0, 255),
        cv::Scalar(255, 255, 0),
        cv::Scalar(255, 0, 255),
        cv::Scalar(0, 255, 255)
    };
    
    for (int mode = 0; mode < trajectories.size(0); ++mode) {
        cv::Scalar color = colors[mode % colors.size()];
        
        for (int i = 0; i < trajectories[mode].size(0) - 1; ++i) {
            float x1 = trajectories[mode][i][0].item<float>() * scale + center_x;
            float y1 = trajectories[mode][i][1].item<float>() * scale + center_y;
            float x2 = trajectories[mode][i + 1][0].item<float>() * scale + center_x;
            float y2 = trajectories[mode][i + 1][1].item<float>() * scale + center_y;
            
            cv::line(img, cv::Point(x1, y1), cv::Point(x2, y2), color, 2);
        }
    }
    
    cv::imwrite(output_path, img);
}

Logger::Logger(const std::string& log_file) {
    log_file_.open(log_file);
}

void Logger::log(const std::string& message) {
    auto now = std::chrono::system_clock::now();
    auto time = std::chrono::system_clock::to_time_t(now);
    
    log_file_ << "[" << std::ctime(&time) << "] " << message << std::endl;
    std::cout << message << std::endl;
}

void Logger::log_metrics(const std::string& phase, 
                         const std::unordered_map<std::string, float>& metrics) {
    log_file_ << phase << " Metrics:" << std::endl;
    for (const auto& pair : metrics) {
        log_file_ << "  " << pair.first << ": " << pair.second << std::endl;
    }
    log_file_ << std::endl;
}

}

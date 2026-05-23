#include "transforms.h"
#include <opencv2/opencv.hpp>

namespace diver {

DataTransform::DataTransform(int img_size, float resize)
    : img_size_(img_size), resize_(resize) {
}

Tensor DataTransform::resize(const Tensor& img, int size) {
    int h = img.size(1);
    int w = img.size(2);
    
    float scale = static_cast<float>(size) / std::max(h, w);
    int new_h = static_cast<int>(h * scale);
    int new_w = static_cast<int>(w * scale);
    
    cv::Mat mat(h, w, CV_32FC3, img.data_ptr());
    cv::Mat resized;
    cv::resize(mat, resized, cv::Size(new_w, new_h));
    
    std::vector<int64_t> shape = {3, new_h, new_w};
    return torch::from_blob(resized.data, shape, torch::kFloat32).clone();
}

Tensor DataTransform::crop(const Tensor& img, int x, int y, int w, int h) {
    return img.slice(1, y, y + h).slice(2, x, x + w);
}

Tensor DataTransform::flip(const Tensor& img, bool horizontal) {
    if (horizontal) {
        return torch::flip(img, {2});
    } else {
        return torch::flip(img, {1});
    }
}

Tensor DataTransform::rotate(const Tensor& img, float angle) {
    int h = img.size(1);
    int w = img.size(2);
    
    cv::Mat mat(h, w, CV_32FC3, img.data_ptr());
    cv::Mat rotated;
    
    cv::Point2f center(w / 2.0, h / 2.0);
    cv::Mat rot_mat = cv::getRotationMatrix2D(center, angle, 1.0);
    cv::warpAffine(mat, rotated, rot_mat, cv::Size(w, h));
    
    std::vector<int64_t> shape = {3, h, w};
    return torch::from_blob(rotated.data, shape, torch::kFloat32).clone();
}

Tensor DataTransform::normalize(const Tensor& img, const Tensor& mean, const Tensor& std) {
    return (img - mean.view({3, 1, 1})) / std.view({3, 1, 1});
}

std::vector<Tensor> DataTransform::transform_images(const std::vector<Tensor>& images,
                                                     const Config& aug_config) {
    std::vector<Tensor> transformed;
    
    for (const auto& img : images) {
        Tensor result = img;
        
        float resize_factor = aug_config.get<float>("resize", 1.0);
        if (resize_factor != 1.0) {
            int new_size = static_cast<int>(img.size(1) * resize_factor);
            result = resize(result, new_size);
        }
        
        bool do_flip = aug_config.get<bool>("flip", false);
        if (do_flip) {
            result = flip(result, true);
        }
        
        float angle = aug_config.get<float>("rotate", 0.0);
        if (angle != 0.0) {
            result = rotate(result, angle);
        }
        
        transformed.push_back(result);
    }
    
    return transformed;
}

DepthMapGenerator::DepthMapGenerator(int downsample, float max_depth)
    : downsample_(downsample), max_depth_(max_depth) {
}

std::vector<Tensor> DepthMapGenerator::generate(
    const std::vector<std::string>& depth_paths,
    const Config& aug_config) {
    
    std::vector<Tensor> depth_maps;
    
    for (const auto& path : depth_paths) {
        Tensor depth = decode_depth(path);
        depth = transform_depth(depth, aug_config);
        
        if (downsample_ > 1) {
            int new_h = depth.size(0) / downsample_;
            int new_w = depth.size(1) / downsample_;
            
            cv::Mat mat(depth.size(0), depth.size(1), CV_32F, depth.data_ptr());
            cv::Mat resized;
            cv::resize(mat, resized, cv::Size(new_w, new_h));
            
            std::vector<int64_t> shape = {new_h, new_w};
            depth = torch::from_blob(resized.data, shape, torch::kFloat32).clone();
        }
        
        depth = torch::clamp(depth, 0.1, max_depth_);
        auto mask = (depth == 0);
        depth.masked_fill_(mask, -1);
        
        depth_maps.push_back(depth);
    }
    
    return depth_maps;
}

Tensor DepthMapGenerator::decode_depth(const std::string& path) {
    cv::Mat depth_img = cv::imread(path, cv::IMREAD_COLOR);
    
    std::vector<cv::Mat> channels;
    cv::split(depth_img, channels);
    
    cv::Mat depth_f;
    depth_img.convertTo(depth_f, CV_32F);
    
    std::vector<int64_t> shape = {depth_img.rows, depth_img.cols};
    Tensor depth = torch::zeros(shape, torch::kFloat32);
    
    for (int i = 0; i < depth_img.rows; ++i) {
        for (int j = 0; j < depth_img.cols; ++j) {
            cv::Vec3b pixel = depth_img.at<cv::Vec3b>(i, j);
            float normalized = (pixel[2] * 65536.0f + pixel[1] * 256.0f + pixel[0]) 
                             / (256.0f * 256.0f * 256.0f - 1.0f);
            depth[i][j] = normalized;
        }
    }
    
    return depth;
}

Tensor DepthMapGenerator::transform_depth(const Tensor& depth, const Config& aug_config) {
    return depth;
}

Tensor BBox3DTransform::transform_boxes(const Tensor& boxes, 
                                         const Tensor& transform_matrix) {
    return boxes;
}

Tensor BBox3DTransform::boxes_to_corners(const Tensor& boxes) {
    return boxes;
}

std::vector<Tensor> BBox3DTransform::corners_to_lines(const Tensor& corners) {
    std::vector<Tensor> lines;
    return lines;
}

Tensor MapTransform::transform_vectors(const Tensor& vectors,
                                        const Tensor& transform_matrix) {
    return vectors;
}

Tensor MapTransform::rasterize_vectors(const Tensor& vectors, 
                                        int height, int width) {
    return torch::zeros({height, width}, torch::kFloat32);
}

}

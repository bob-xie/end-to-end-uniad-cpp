#pragma once

#include <torch/torch.h>
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include "common.h"

namespace diver {

class DataTransform {
public:
    DataTransform(int img_size = 256, float resize = 1.0);
    
    Tensor resize(const Tensor& img, int size);
    Tensor crop(const Tensor& img, int x, int y, int w, int h);
    Tensor flip(const Tensor& img, bool horizontal = true);
    Tensor rotate(const Tensor& img, float angle);
    Tensor normalize(const Tensor& img, const Tensor& mean, const Tensor& std);
    
    std::vector<Tensor> transform_images(const std::vector<Tensor>& images,
                                         const Config& aug_config);
    
private:
    int img_size_;
    float resize_;
};

class DepthMapGenerator {
public:
    DepthMapGenerator(int downsample = 1, float max_depth = 60.0);
    
    std::vector<Tensor> generate(const std::vector<std::string>& depth_paths,
                                 const Config& aug_config);
    
private:
    int downsample_;
    float max_depth_;
    
    Tensor decode_depth(const std::string& path);
    Tensor transform_depth(const Tensor& depth, const Config& aug_config);
};

class BBox3DTransform {
public:
    static Tensor transform_boxes(const Tensor& boxes, 
                                   const Tensor& transform_matrix);
    static Tensor boxes_to_corners(const Tensor& boxes);
    static std::vector<Tensor> corners_to_lines(const Tensor& corners);
};

class MapTransform {
public:
    static Tensor transform_vectors(const Tensor& vectors,
                                     const Tensor& transform_matrix);
    static Tensor rasterize_vectors(const Tensor& vectors, 
                                     int height, int width);
};

}

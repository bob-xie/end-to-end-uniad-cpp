#pragma once

#include <torch/torch.h>
#include "common.h"

namespace diver {

class GridMaskImpl : public torch::nn::Module {
public:
    GridMaskImpl(bool use_h, bool use_w, int rotate = 1, 
                 bool offset = false, float ratio = 0.5, 
                 int mode = 0, float prob = 1.0);
    
    Tensor forward(Tensor x);
    void set_prob(int epoch, int max_epoch);
    
private:
    bool use_h_;
    bool use_w_;
    int rotate_;
    bool offset_;
    float ratio_;
    int mode_;
    float st_prob_;
    float prob_;
};

TORCH_MODULE(GridMask);

}

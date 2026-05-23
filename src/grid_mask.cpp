#include "grid_mask.h"
#include <random>

namespace diver {

GridMaskImpl::GridMaskImpl(bool use_h, bool use_w, int rotate, 
                           bool offset, float ratio, int mode, float prob)
    : use_h_(use_h), use_w_(use_w), rotate_(rotate),
      offset_(offset), ratio_(ratio), mode_(mode), 
      st_prob_(prob), prob_(prob) {
}

void GridMaskImpl::set_prob(int epoch, int max_epoch) {
    prob_ = st_prob_ * epoch / max_epoch;
}

Tensor GridMaskImpl::forward(Tensor x) {
    if (!is_training()) {
        return x;
    }
    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(0.0, 1.0);
    
    if (dis(gen) > prob_) {
        return x;
    }
    
    int64_t n = x.size(0);
    int64_t c = x.size(1);
    int64_t h = x.size(2);
    int64_t w = x.size(3);
    
    x = x.view({-1, h, w});
    
    int64_t hh = static_cast<int64_t>(1.5 * h);
    int64_t ww = static_cast<int64_t>(1.5 * w);
    
    std::uniform_int_distribution<int> d_dis(2, h - 1);
    int d = d_dis(gen);
    
    int l = std::min(std::max(static_cast<int>(d * ratio_ + 0.5), 1), d - 1);
    
    auto mask = torch::ones({hh, ww}, torch::kFloat32);
    
    std::uniform_int_distribution<int> st_dis(0, d - 1);
    int st_h = st_dis(gen);
    int st_w = st_dis(gen);
    
    if (use_h_) {
        for (int i = 0; i < hh / d; ++i) {
            int s = d * i + st_h;
            int t = std::min(s + l, static_cast<int>(hh));
            mask.slice(0, s, t) = 0;
        }
    }
    
    if (use_w_) {
        for (int i = 0; i < ww / d; ++i) {
            int s = d * i + st_w;
            int t = std::min(s + l, static_cast<int>(ww));
            mask.slice(1, s, t) = 0;
        }
    }
    
    std::uniform_int_distribution<int> r_dis(0, rotate_ - 1);
    int r = rotate_ > 1 ? r_dis(gen) : 0;
    
    if (r > 0) {
        mask = torch::rot90(mask, r / 90, {0, 1});
    }
    
    int start_h = (hh - h) / 2;
    int start_w = (ww - w) / 2;
    mask = mask.slice(0, start_h, start_h + h).slice(1, start_w, start_w + w);
    
    if (mode_ == 1) {
        mask = 1 - mask;
    }
    
    mask = mask.to(x.device());
    mask = mask.expand_as(x);
    
    if (offset_) {
        auto offset_tensor = torch::randn({h, w}, torch::kFloat32) * 2 - 1;
        offset_tensor = offset_tensor.to(x.device());
        x = x * mask + offset_tensor * (1 - mask);
    } else {
        x = x * mask;
    }
    
    return x.view({n, c, h, w});
}

}

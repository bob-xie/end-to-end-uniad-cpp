# DIVER C++ Implementation

This is the C++ implementation of the DIVER (Reinforced Diffusion Breaks Imitation Bottlenecks in End-to-End Autonomous Driving) project.

## Project Structure

```
fanyi/
├── CMakeLists.txt          # Build configuration
├── include/                # Header files
│   ├── common.h           # Common data structures and types
│   ├── momad.h            # MomAD model
│   ├── focalad_head.h     # FocalAD head
│   ├── detection_head.h   # Detection head
│   ├── map_head.h         # Map head
│   ├── motion_plan_head.h # Motion and planning head
│   ├── instance_bank.h    # Instance bank for tracking
│   ├── grid_mask.h        # Grid mask augmentation
│   ├── dataset.h          # Dataset classes
│   ├── transforms.h       # Data transformations
│   └── utils.h            # Utility functions
├── src/                    # Source files
│   ├── momad.cpp
│   ├── focalad_head.cpp
│   ├── detection_head.cpp
│   ├── map_head.cpp
│   ├── motion_plan_head.cpp
│   ├── instance_bank.cpp
│   ├── grid_mask.cpp
│   ├── dataset.cpp
│   ├── transforms.cpp
│   └── utils.cpp
└── tools/                  # Executable tools
    ├── train.cpp          # Training script
    ├── test.cpp           # Testing script
    └── inference.cpp      # Inference script
```

## Dependencies

- **LibTorch** (PyTorch C++ API) >= 1.9.0
- **OpenCV** >= 4.0
- **Eigen3** >= 3.3
- **CMake** >= 3.14
- **C++17** compatible compiler

## Installation

### 1. Install LibTorch

```bash
# Download LibTorch (CPU version)
wget https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.0.0%2Bcpu.zip
unzip libtorch-cxx11-abi-shared-with-deps-2.0.0+cpu.zip

# For CUDA version, use:
# wget https://download.pytorch.org/libtorch/cu118/libtorch-cxx11-abi-shared-with-deps-2.0.0%2Bcu118.zip
```

### 2. Install OpenCV and Eigen3

```bash
# Ubuntu/Debian
sudo apt-get install libopencv-dev libeigen3-dev

# macOS
brew install opencv eigen
```

### 3. Build the Project

```bash
cd fanyi
mkdir build && cd build
cmake -DCMAKE_PREFIX_PATH=/path/to/libtorch ..
make -j$(nproc)
```

## Usage

### Training

```bash
./diver_train <config_file> <work_dir>

# Example:
./diver_train config.txt ./work_dirs/diver_exp
```

### Testing

```bash
./diver_test <checkpoint> <output_file>

# Example:
./diver_test model.pt results.csv
```

### Inference

```bash
./diver_inference <checkpoint> <image_paths...>

# Example:
./diver_inference model.pt img1.jpg img2.jpg img3.jpg img4.jpg img5.jpg img6.jpg
```

## Model Architecture

The C++ implementation includes:

1. **MomAD**: Main model class that integrates all components
2. **FocalADHead**: Multi-task head for detection, mapping, and planning
3. **DetectionHead**: 3D object detection
4. **MapHead**: HD map construction
5. **MotionPlanHead**: Motion prediction and trajectory planning
6. **InstanceBank**: Instance tracking across frames
7. **GridMask**: Data augmentation technique

## Key Features

- **Multi-mode Trajectory Generation**: Generates diverse driving trajectories
- **3D Object Detection**: Detects surrounding vehicles and pedestrians
- **HD Map Construction**: Builds semantic maps from camera images
- **Motion Prediction**: Predicts future motion of surrounding agents
- **End-to-End Planning**: Plans ego-vehicle trajectory directly from images

## Differences from Python Version

1. **Memory Management**: C++ uses RAII and smart pointers instead of Python's garbage collection
2. **Type Safety**: C++ is statically typed, requiring explicit type declarations
3. **Performance**: C++ version can be faster for certain operations, especially with proper optimization
4. **Build System**: Uses CMake instead of setup.py/pip

## Configuration

Create a config file with the following parameters:

```
max_epochs=100
lr=0.0001
batch_size=2
embed_dims=256
num_anchor=900
num_classes=10
```

## Model Weights

To use pre-trained weights from the Python version:

```python
# In Python
import torch
model = MomAD(...)
torch.save(model.state_dict(), 'model.pt')
```

Then load in C++:

```cpp
torch::load(model, "model.pt");
```

## Performance Optimization

For better performance:

1. Use CUDA if available
2. Enable compiler optimizations: `-O3`
3. Use appropriate batch sizes
4. Consider quantization for deployment

## License

This project follows the same license as the original DIVER project.

## Citation

```bibtex
@article{song2025breaking,
  title={Breaking imitation bottlenecks: Reinforced diffusion powers diverse trajectory generation},
  author={Song, Ziying and Liu, Lin and Pan, Hongyu and Liao, Bencheng and Guo, Mingzhe and Yang, Lei and Zhang, Yongchang and Xu, Shaoqing and Jia, Caiyan and Luo, Yadan},
  journal={arXiv preprint arXiv:2507.04049},
  year={2025}
}
```

## Acknowledgements

- Original Python implementation: [DIVER](https://github.com/xxx/DIVER)
- LibTorch: [PyTorch C++ API](https://pytorch.org/cppdocs/)

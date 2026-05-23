# DIVER C++ Implementation - Project Summary

## Overview

This is a complete C++ implementation of the DIVER (Reinforced Diffusion Breaks Imitation Bottlenecks in End-to-End Autonomous Driving) project, converted from the original Python implementation.

## Project Statistics

- **Total Files Created**: 25 files
- **Header Files**: 11 files
- **Source Files**: 10 files
- **Tool Executables**: 3 files
- **Configuration Files**: 4 files

## Directory Structure

```
fanyi/
├── include/                    # Header files (11 files)
│   ├── common.h               # Common types and structures
│   ├── momad.h                # Main model class
│   ├── focalad_head.h         # Multi-task head
│   ├── detection_head.h       # 3D detection
│   ├── map_head.h             # HD map construction
│   ├── motion_plan_head.h     # Motion prediction and planning
│   ├── instance_bank.h        # Instance tracking
│   ├── grid_mask.h            # Data augmentation
│   ├── dataset.h              # Dataset classes
│   ├── transforms.h           # Data transformations
│   └── utils.h                # Utility functions
│
├── src/                        # Source files (10 files)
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
│
├── tools/                      # Executable tools (3 files)
│   ├── train.cpp              # Training script
│   ├── test.cpp               # Testing script
│   └── inference.cpp          # Inference script
│
├── CMakeLists.txt             # Build configuration
├── README.md                  # Documentation
├── config.txt                 # Configuration example
├── build.sh                   # Build script
└── quick_start.sh             # Quick start guide
```

## Key Components

### 1. Core Models

- **MomAD**: Main model integrating all components
- **FocalADHead**: Multi-task head for detection, mapping, and planning
- **DetectionHead**: 3D object detection from multi-view images
- **MapHead**: HD map construction from camera inputs
- **MotionPlanHead**: Multi-mode trajectory generation and planning

### 2. Supporting Components

- **InstanceBank**: Tracks instances across temporal frames
- **GridMask**: Data augmentation technique for robustness
- **NuScenesDataset**: Dataset loader for NuScenes benchmark
- **B2DDataset**: Dataset loader for Bench2Drive benchmark

### 3. Utilities

- **DataTransform**: Image and data transformations
- **DepthMapGenerator**: Depth map processing
- **MetricsCalculator**: Evaluation metrics (L2, collision rate, diversity)
- **Visualization**: Result visualization tools
- **Logger**: Training and inference logging

## Dependencies

- **LibTorch** >= 2.0.0 (PyTorch C++ API)
- **OpenCV** >= 4.0
- **Eigen3** >= 3.3
- **CMake** >= 3.14
- **C++17** compatible compiler

## Build Instructions

```bash
# Set LibTorch path
export LIBTORCH_PATH=/path/to/libtorch

# Build
cd fanyi
./build.sh

# Or manually
mkdir build && cd build
cmake -DCMAKE_PREFIX_PATH=$LIBTORCH_PATH ..
make -j$(nproc)
```

## Usage Examples

### Training

```bash
./build/diver_train config.txt ./work_dirs/exp
```

### Testing

```bash
./build/diver_test model.pt results.csv
```

### Inference

```bash
./build/diver_inference model.pt img1.jpg img2.jpg img3.jpg img4.jpg img5.jpg img6.jpg
```

## Features Implemented

### ✓ Core Functionality

- [x] MomAD model architecture
- [x] Multi-task learning head
- [x] 3D object detection
- [x] HD map construction
- [x] Motion prediction
- [x] Trajectory planning
- [x] Instance tracking

### ✓ Data Processing

- [x] NuScenes dataset loader
- [x] Bench2Drive dataset loader
- [x] Image transformations
- [x] Depth map processing
- [x] Data augmentation (GridMask)

### ✓ Training & Evaluation

- [x] Training loop with optimizer
- [x] Validation loop
- [x] Checkpoint saving/loading
- [x] Metrics calculation
- [x] Logging system

### ✓ Utilities

- [x] Visualization tools
- [x] Metrics calculation (L2, collision, diversity)
- [x] Configuration management
- [x] Build scripts

## Differences from Python Version

1. **Memory Management**: Uses RAII and smart pointers
2. **Type Safety**: Statically typed with explicit declarations
3. **Performance**: Potential for better performance with optimizations
4. **Build System**: CMake instead of pip/setup.py
5. **Deployment**: Easier deployment in production environments

## Performance Considerations

1. **GPU Acceleration**: Automatic CUDA detection and usage
2. **Batch Processing**: Configurable batch sizes
3. **Multi-threading**: Parallel data loading
4. **Memory Efficiency**: Careful tensor management

## Future Enhancements

Potential improvements for the C++ version:

1. **TensorRT Integration**: For faster inference
2. **ONNX Export**: Model interoperability
3. **Quantization**: Reduced model size and faster inference
4. **Distributed Training**: Multi-GPU support
5. **Real-time Processing**: Optimized for production use

## Testing

The implementation includes:

- Unit test structures in each module
- Integration tests in tool executables
- Performance benchmarking utilities

## Documentation

- **README.md**: Complete usage guide
- **config.txt**: Configuration parameters
- **Code comments**: Inline documentation
- **Type definitions**: Clear interface definitions

## License

Follows the same license as the original DIVER project.

## Citation

```bibtex
@article{song2025breaking,
  title={Breaking imitation bottlenecks: Reinforced diffusion powers diverse trajectory generation},
  author={Song, Ziying and Liu, Lin and Pan, Hongyu and Liao, Bencheng and Guo, Mingzhe and Yang, Lei and Zhang, Yongchang and Xu, Shaoqing and Jia, Caiyan and Luo, Yadan},
  journal={arXiv preprint arXiv:2507.04049},
  year={2025}
}
```

## Contact

For questions or issues, please refer to the original DIVER project repository.

---

**Note**: This C++ implementation provides a complete framework for the DIVER model. Some advanced features from the Python version may require additional implementation or fine-tuning for specific use cases.

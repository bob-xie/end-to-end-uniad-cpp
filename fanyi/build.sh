#!/bin/bash

# Build script for DIVER C++ implementation

set -e

echo "==================================="
echo "Building DIVER C++ Implementation"
echo "==================================="

# Check if LibTorch is installed
if [ -z "$LIBTORCH_PATH" ]; then
    echo "Error: LIBTORCH_PATH environment variable not set"
    echo "Please set it to your LibTorch installation path:"
    echo "  export LIBTORCH_PATH=/path/to/libtorch"
    exit 1
fi

# Create build directory
BUILD_DIR="build"
if [ -d "$BUILD_DIR" ]; then
    echo "Cleaning existing build directory..."
    rm -rf "$BUILD_DIR"
fi

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# Configure with CMake
echo "Configuring project with CMake..."
cmake -DCMAKE_PREFIX_PATH="$LIBTORCH_PATH" \
      -DCMAKE_BUILD_TYPE=Release \
      ..

# Build
echo "Building project..."
make -j$(nproc)

echo "==================================="
echo "Build completed successfully!"
echo "==================================="
echo ""
echo "Executables are located in: $BUILD_DIR"
echo ""
echo "To run training:"
echo "  ./diver_train config.txt ./work_dirs/exp"
echo ""
echo "To run testing:"
echo "  ./diver_test model.pt results.csv"
echo ""
echo "To run inference:"
echo "  ./diver_inference model.pt image1.jpg image2.jpg ..."

#!/bin/bash

# Quick start script for DIVER C++ implementation

echo "==================================="
echo "DIVER C++ Quick Start"
echo "==================================="
echo ""

# Check dependencies
echo "Checking dependencies..."

# Check for CMake
if ! command -v cmake &> /dev/null; then
    echo "Error: CMake not found. Please install CMake >= 3.14"
    exit 1
fi
echo "✓ CMake found: $(cmake --version | head -n1)"

# Check for C++ compiler
if command -v g++ &> /dev/null; then
    echo "✓ g++ found: $(g++ --version | head -n1)"
elif command -v clang++ &> /dev/null; then
    echo "✓ clang++ found: $(clang++ --version | head -n1)"
else
    echo "Error: No C++ compiler found"
    exit 1
fi

# Check for OpenCV
if pkg-config --exists opencv4; then
    echo "✓ OpenCV found: $(pkg-config --modversion opencv4)"
elif pkg-config --exists opencv; then
    echo "✓ OpenCV found: $(pkg-config --modversion opencv)"
else
    echo "Warning: OpenCV not found via pkg-config"
    echo "  Make sure OpenCV is installed and CMake can find it"
fi

# Check for Eigen3
if pkg-config --exists eigen3; then
    echo "✓ Eigen3 found: $(pkg-config --modversion eigen3)"
else
    echo "Warning: Eigen3 not found via pkg-config"
fi

# Check for LibTorch
if [ -z "$LIBTORCH_PATH" ]; then
    echo ""
    echo "Error: LIBTORCH_PATH not set!"
    echo ""
    echo "Please download and install LibTorch:"
    echo "  1. Download from: https://pytorch.org/get-started/locally/"
    echo "  2. Extract to a directory (e.g., ~/libtorch)"
    echo "  3. Set environment variable:"
    echo "     export LIBTORCH_PATH=~/libtorch"
    echo ""
    echo "For CPU version:"
    echo "  wget https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.0.0%2Bcpu.zip"
    echo "  unzip libtorch-cxx11-abi-shared-with-deps-2.0.0+cpu.zip"
    echo "  export LIBTORCH_PATH=\$(pwd)/libtorch"
    echo ""
    exit 1
else
    echo "✓ LibTorch path: $LIBTORCH_PATH"
fi

echo ""
echo "All dependencies found!"
echo ""
echo "To build the project, run:"
echo "  ./build.sh"
echo ""
echo "Or manually:"
echo "  mkdir build && cd build"
echo "  cmake -DCMAKE_PREFIX_PATH=\$LIBTORCH_PATH .."
echo "  make -j\$(nproc)"
echo ""

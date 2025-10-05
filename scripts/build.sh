#!/bin/bash

# Simple build script for CUDA Ray Tracer

set -e

echo "🔨 Building CUDA Ray Tracer..."

# Create build directory if it doesn't exist
if [ ! -d "build" ]; then
    mkdir build
fi

cd build

# Configure with CMake
echo "⚙️  Configuring with CMake..."
cmake ..

# Build with all available cores
echo "🏗️  Compiling..."
make -j$(nproc)

echo ""
echo "✅ Build complete!"
echo ""
echo "Executables:"
echo "  - ./cuda_raytracer     (Main renderer)"
echo "  - ./benchmark_raytracer (Performance benchmark)"
echo ""


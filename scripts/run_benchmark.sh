#!/bin/bash

# Benchmark script for CUDA Ray Tracer

echo "📊 CUDA Ray Tracer Benchmark Suite"
echo "===================================="
echo ""

# Check if executable exists
if [ ! -f "build/benchmark_raytracer" ]; then
    echo "❌ Error: benchmark_raytracer not found. Please build first."
    echo "   Run: ./scripts/build.sh"
    exit 1
fi

# Show GPU info
echo "GPU Information:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
echo ""

# Run benchmark
cd build
./benchmark_raytracer

echo ""
echo "💡 Tips for better performance:"
echo "  - Close other GPU applications"
echo "  - Use GPU with higher compute capability"
echo "  - Enable GPU persistence mode: sudo nvidia-smi -pm 1"
echo "  - Set performance mode: sudo nvidia-smi -pl <power_limit>"
echo ""


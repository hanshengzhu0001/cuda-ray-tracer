#!/bin/bash

# Profiling script for CUDA Ray Tracer

echo "🔍 CUDA Ray Tracer Profiling Suite"
echo "===================================="
echo ""

# Check if executable exists
if [ ! -f "build/cuda_raytracer" ]; then
    echo "❌ Error: cuda_raytracer not found. Please build first."
    echo "   Run: ./scripts/build.sh"
    exit 1
fi

cd build

# Built-in profiling
echo "1️⃣  Running with built-in profiler..."
./cuda_raytracer
echo ""

# Check if nsys is available
if command -v nsys &> /dev/null; then
    echo "2️⃣  Running NVIDIA Nsight Systems profiling..."
    nsys profile --stats=true -o nsys_report ./cuda_raytracer
    echo ""
    echo "📊 Nsight Systems report saved: nsys_report.nsys-rep"
    echo "   View with: nsys-ui nsys_report.nsys-rep"
    echo ""
else
    echo "⚠️  Nsight Systems not found. Skipping nsys profiling."
    echo "   Install: sudo apt install nsight-systems"
    echo ""
fi

# Check if ncu is available
if command -v ncu &> /dev/null; then
    echo "3️⃣  Running NVIDIA Nsight Compute profiling..."
    echo "   (This may take a few minutes...)"
    ncu --set full -o ncu_report ./cuda_raytracer
    echo ""
    echo "📊 Nsight Compute report saved: ncu_report.ncu-rep"
    echo "   View with: ncu-ui ncu_report.ncu-rep"
    echo ""
else
    echo "⚠️  Nsight Compute not found. Skipping ncu profiling."
    echo "   Install: sudo apt install nsight-compute"
    echo ""
fi

echo "✅ Profiling complete!"
echo ""
echo "Summary:"
echo "  - Built-in profiling: Displayed above"
echo "  - Output image: output.ppm"
if command -v nsys &> /dev/null; then
    echo "  - Nsys report: nsys_report.nsys-rep"
fi
if command -v ncu &> /dev/null; then
    echo "  - Ncu report: ncu_report.ncu-rep"
fi
echo ""


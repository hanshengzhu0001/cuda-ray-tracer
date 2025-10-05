#!/bin/bash

# CUDA Ray Tracer - AWS EC2 Setup Script
# This script automates the setup process on a fresh Ubuntu EC2 instance

set -e  # Exit on error

echo "=========================================="
echo "  CUDA Ray Tracer - EC2 Setup Script"
echo "=========================================="
echo ""

# Update system
echo "📦 Updating system packages..."
sudo apt update
sudo apt upgrade -y

# Install build tools
echo "🔨 Installing build tools..."
sudo apt install -y \
    build-essential \
    cmake \
    git \
    wget \
    curl \
    vim

# Check if CUDA is already installed
if command -v nvcc &> /dev/null; then
    echo "✅ CUDA is already installed"
    nvcc --version
else
    echo "📥 Installing CUDA Toolkit..."
    
    # Detect Ubuntu version
    UBUNTU_VERSION=$(lsb_release -rs)
    
    if [ "$UBUNTU_VERSION" = "22.04" ]; then
        # Ubuntu 22.04
        wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-ubuntu2204.pin
        sudo mv cuda-ubuntu2204.pin /etc/apt/preferences.d/cuda-repository-pin-600
        wget https://developer.download.nvidia.com/compute/cuda/12.3.0/local_installers/cuda-repo-ubuntu2204-12-3-local_12.3.0-545.23.06-1_amd64.deb
        sudo dpkg -i cuda-repo-ubuntu2204-12-3-local_12.3.0-545.23.06-1_amd64.deb
        sudo cp /var/cuda-repo-ubuntu2204-12-3-local/cuda-*-keyring.gpg /usr/share/keyrings/
    elif [ "$UBUNTU_VERSION" = "20.04" ]; then
        # Ubuntu 20.04
        wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-ubuntu2004.pin
        sudo mv cuda-ubuntu2004.pin /etc/apt/preferences.d/cuda-repository-pin-600
        wget https://developer.download.nvidia.com/compute/cuda/12.3.0/local_installers/cuda-repo-ubuntu2004-12-3-local_12.3.0-545.23.06-1_amd64.deb
        sudo dpkg -i cuda-repo-ubuntu2004-12-3-local_12.3.0-545.23.06-1_amd64.deb
        sudo cp /var/cuda-repo-ubuntu2004-12-3-local/cuda-*-keyring.gpg /usr/share/keyrings/
    fi
    
    sudo apt update
    sudo apt install -y cuda
    
    # Set environment variables
    echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
    echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
    export PATH=/usr/local/cuda/bin:$PATH
    export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
fi

# Verify NVIDIA driver and GPU
echo ""
echo "🎮 Checking GPU status..."
nvidia-smi

# Install AWS CLI (optional, useful for S3 transfers)
echo ""
echo "☁️  Installing AWS CLI..."
if ! command -v aws &> /dev/null; then
    curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip"
    unzip awscliv2.zip
    sudo ./aws/install
    rm -rf aws awscliv2.zip
else
    echo "✅ AWS CLI already installed"
fi

# Clone repository (if not already present)
echo ""
if [ ! -d "$HOME/cuda_rendering" ]; then
    echo "📂 Repository not found. Please clone your repository:"
    echo "   git clone <your-repo-url> ~/cuda_rendering"
else
    echo "✅ Repository found at ~/cuda_rendering"
fi

echo ""
echo "=========================================="
echo "  ✅ Setup Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "  1. cd ~/cuda_rendering"
echo "  2. mkdir build && cd build"
echo "  3. cmake .."
echo "  4. make -j\$(nproc)"
echo "  5. ./cuda_raytracer"
echo ""
echo "For profiling:"
echo "  - nsys profile ./cuda_raytracer"
echo "  - ncu --set full ./cuda_raytracer"
echo ""


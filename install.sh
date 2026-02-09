#!/bin/bash
# Install MatEverything dependencies

set -e

echo "Installing faust-cchardet (replaces cchardet)..."
pip install faust-cchardet>=2.1.18

echo "Installing SAM2..."
pip install sam-2 @ git+https://github.com/facebookresearch/sam2.git

echo "Installing MatAnyone (without cchardet)..."
pip install --no-deps matanyone @ git+https://github.com/pq-yang/MatAnyone.git

echo "Installing MatAnyone dependencies (excluding cchardet)..."
pip install thinplate kornia einops hickle

echo "Installing remaining requirements..."
pip install gradio>=6.0.0 numpy>=1.24.0 pillow>=10.0.0 opencv-python>=4.8.0 torch>=2.5.1 torchvision>=0.20.1

echo "Done!"

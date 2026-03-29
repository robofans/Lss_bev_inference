#!/bin/bash

docker run --gpus all -it --rm --shm-size=16G \
  -v $(pwd):/workspace \
  -w /workspace \
  nvcr.io/nvidia/pytorch:tensorrt8.6 \
  bash
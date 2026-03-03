#!/bin/bash
# 运行 Hand Depth 脚本
# 使用方法: 在终端中执行 bash run_hand_depth.sh
cd "$(dirname "$0")/Depth-Anything-V2/metric_depth"
../../.venv/bin/python hand_depth.py

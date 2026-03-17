#!/bin/bash
# Jetson Orin Nano Super — rPPG 环境准备脚本
# JetPack 6 + IMX219 摄像头
#
# 用法: ssh 到 Jetson 后运行
#   chmod +x jetson_setup_rppg.sh && ./jetson_setup_rppg.sh

set -e

echo "=== Jetson rPPG 环境准备 ==="

# 1. 系统依赖
echo "[1/5] 安装系统依赖..."
sudo apt-get update
sudo apt-get install -y \
    python3-pip python3-dev \
    libopencv-dev python3-opencv \
    libhdf5-dev libatlas-base-dev \
    gstreamer1.0-tools gstreamer1.0-plugins-good

# 2. PyTorch for JetPack 6 (CUDA 12.x)
echo "[2/5] 检查 PyTorch..."
if python3 -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')" 2>/dev/null; then
    echo "PyTorch 已安装"
else
    echo "需要安装 PyTorch for JetPack 6"
    echo "请从 NVIDIA 论坛下载 JetPack 6 专用 wheel:"
    echo "  https://forums.developer.nvidia.com/t/pytorch-for-jetson/"
    echo "  pip3 install torch-xxx-linux_aarch64.whl"
    echo "跳过，继续其他安装..."
fi

# 3. Python 依赖
echo "[3/5] 安装 Python 依赖..."
pip3 install --upgrade pip
pip3 install numpy scipy matplotlib
pip3 install mediapipe  # 人脸检测，比 Haar cascade 更准

# 4. Clone Deep-rPPG
echo "[4/5] Clone Deep-rPPG..."
MAGIC_DIR="$HOME/magic"
mkdir -p "$MAGIC_DIR"
cd "$MAGIC_DIR"

if [ ! -d "Deep-rPPG" ]; then
    git clone https://github.com/terbed/Deep-rPPG.git
    echo "Deep-rPPG cloned"
else
    echo "Deep-rPPG already exists"
fi

# 5. 测试摄像头
echo "[5/5] 测试 IMX219 摄像头..."
python3 -c "
import cv2
# GStreamer pipeline for IMX219
gst = 'nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=640, height=480, format=NV12, framerate=30/1 ! nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! appsink'
cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)
if cap.isOpened():
    ret, frame = cap.read()
    if ret:
        print(f'摄像头 OK: {frame.shape}')
    cap.release()
else:
    print('摄像头打不开，检查 IMX219 连接')
"

echo ""
echo "=== 环境准备完成 ==="
echo "下一步: python3 ~/magic/Deep-rPPG/nano/realtime_demo.py"
echo "或者: scp camera.py 到 Jetson 运行自定义 rPPG"

"""
rPPG 摄像头采集与心率估算

在 Jetson Orin Nano Super 上使用 IMX219 摄像头，
通过 Deep-rPPG 模型实时估算心率。

用法 (Jetson):
    python camera.py --device /dev/video0 --model physnet
"""

import argparse
import time
import numpy as np

try:
    import cv2
except ImportError:
    print("OpenCV not installed. Run: pip install opencv-python")
    raise


class RPPGCamera:
    """rPPG 摄像头采集器"""

    def __init__(self, device: int | str = 0, width: int = 640, height: int = 480, fps: int = 30):
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps
        self.cap = None

    def open(self):
        """打开摄像头"""
        # Jetson 使用 GStreamer pipeline 获取 IMX219
        if isinstance(self.device, str) and self.device.startswith('/dev/'):
            gst_pipeline = (
                f"nvarguscamerasrc sensor-id=0 ! "
                f"video/x-raw(memory:NVMM), width={self.width}, height={self.height}, "
                f"format=NV12, framerate={self.fps}/1 ! "
                f"nvvidconv flip-method=0 ! "
                f"video/x-raw, width={self.width}, height={self.height}, format=BGRx ! "
                f"videoconvert ! video/x-raw, format=BGR ! appsink"
            )
            self.cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
        else:
            self.cap = cv2.VideoCapture(int(self.device) if isinstance(self.device, str) else self.device)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera: {self.device}")
        print(f"[rppg] Camera opened: {self.width}x{self.height} @ {self.fps}fps")

    def read_frame(self) -> np.ndarray | None:
        """读取一帧 BGR 图像"""
        ret, frame = self.cap.read()
        return frame if ret else None

    def close(self):
        if self.cap:
            self.cap.release()


def extract_roi_mean(frame: np.ndarray, face_bbox: tuple) -> np.ndarray:
    """从人脸 ROI 区域提取 RGB 均值信号"""
    x, y, w, h = face_bbox
    # 取前额区域 (上半部分，去除眉毛以下)
    forehead_y = y + int(h * 0.1)
    forehead_h = int(h * 0.3)
    roi = frame[forehead_y:forehead_y + forehead_h, x + int(w * 0.2):x + int(w * 0.8)]

    if roi.size == 0:
        return np.zeros(3)

    # BGR -> RGB mean
    return roi.mean(axis=(0, 1))[::-1]


def estimate_heart_rate_pos(signal: np.ndarray, fps: float) -> float:
    """POS (Plane-Orthogonal-to-Skin) 算法估算心率

    Wang, W., den Brinker, A. C., Stuijk, S., & de Haan, G. (2017).
    Algorithmic Principles of Remote PPG. IEEE TBME.
    """
    if len(signal) < fps * 2:  # 至少2秒数据
        return 0.0

    # 归一化
    mean = signal.mean(axis=0)
    if np.any(mean == 0):
        return 0.0
    normalized = signal / mean

    # POS 投影
    # S1 = G - B, S2 = G + B - 2R  (简化版)
    r, g, b = normalized[:, 0], normalized[:, 1], normalized[:, 2]
    s1 = g - b
    s2 = g + b - 2 * r

    # 带通滤波 (0.7 - 3.5 Hz = 42 - 210 BPM)
    from scipy.signal import butter, filtfilt

    low = 0.7 / (fps / 2)
    high = 3.5 / (fps / 2)
    b_coeff, a_coeff = butter(4, [low, high], btype='band')

    s1_filtered = filtfilt(b_coeff, a_coeff, s1)
    s2_filtered = filtfilt(b_coeff, a_coeff, s2)

    # 自适应组合
    alpha = np.std(s1_filtered) / (np.std(s2_filtered) + 1e-8)
    pulse = s1_filtered + alpha * s2_filtered

    # FFT 找峰值频率
    fft = np.fft.rfft(pulse * np.hanning(len(pulse)))
    freqs = np.fft.rfftfreq(len(pulse), d=1.0 / fps)

    # 只看心率范围 (42-210 BPM)
    mask = (freqs >= 0.7) & (freqs <= 3.5)
    if not mask.any():
        return 0.0

    peak_idx = np.argmax(np.abs(fft[mask]))
    peak_freq = freqs[mask][peak_idx]

    return peak_freq * 60.0  # Hz -> BPM


def main():
    parser = argparse.ArgumentParser(description='rPPG Camera Heart Rate')
    parser.add_argument('--device', default='0', help='Camera device (0, /dev/video0)')
    parser.add_argument('--duration', type=int, default=30, help='Recording duration (seconds)')
    args = parser.parse_args()

    cam = RPPGCamera(device=args.device)
    cam.open()

    # 简单人脸检测 (Haar cascade)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    rgb_signals = []
    fps = 30
    start_time = time.time()

    print(f"[rppg] Recording for {args.duration}s... Look at the camera.")

    while time.time() - start_time < args.duration:
        frame = cam.read_frame()
        if frame is None:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) > 0:
            x, y, w, h = faces[0]
            roi_mean = extract_roi_mean(frame, (x, y, w, h))
            rgb_signals.append(roi_mean)

            # 实时心率估算 (每2秒更新)
            if len(rgb_signals) >= fps * 2 and len(rgb_signals) % fps == 0:
                signal = np.array(rgb_signals[-fps * 10:])  # 最近10秒
                hr = estimate_heart_rate_pos(signal, fps)
                if hr > 0:
                    print(f"  Heart Rate: {hr:.0f} BPM ({len(rgb_signals) / fps:.0f}s)")

            # 画框
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.imshow('rPPG', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.close()
    cv2.destroyAllWindows()

    # 最终心率
    if rgb_signals:
        signal = np.array(rgb_signals)
        hr = estimate_heart_rate_pos(signal, fps)
        print(f"\n[rppg] Final Heart Rate: {hr:.0f} BPM (from {len(signal)} frames)")


if __name__ == '__main__':
    main()

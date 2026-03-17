"""
IWR6843ISK 串口数据读取

连接方式：IWR6843ISK + MMWAVEICBOOST 通过 USB 连接电脑，会出现两个串口：
- CLI port (较低编号): 用于发送配置命令 (115200 baud)
- Data port (较高编号): 用于接收数据帧 (921600 baud)

用法:
    python serial_reader.py --cli COM3 --data COM4 --config ../configs/iwr6843_vital_signs.cfg
"""

import serial
import time
import struct
import argparse
import numpy as np

# TI mmWave 数据帧魔数
MAGIC_WORD = b'\x02\x01\x04\x03\x06\x05\x08\x07'

# TLV 类型定义 (OOB demo)
TLV_DETECTED_POINTS = 1
TLV_RANGE_PROFILE = 2
TLV_NOISE_PROFILE = 3
TLV_AZIMUTH_STATIC_HEATMAP = 4
TLV_RANGE_DOPPLER_HEATMAP = 5
TLV_STATS = 6
TLV_DETECTED_POINTS_SIDE_INFO = 7
TLV_VITAL_SIGNS = 9


class IWR6843Reader:
    """IWR6843ISK 串口数据读取器"""

    def __init__(self, cli_port: str, data_port: str,
                 cli_baud: int = 115200, data_baud: int = 921600):
        self.cli_port_name = cli_port
        self.data_port_name = data_port
        self.cli_baud = cli_baud
        self.data_baud = data_baud
        self.cli = None
        self.data = None

    def connect(self):
        """打开串口连接"""
        self.cli = serial.Serial(self.cli_port_name, self.cli_baud, timeout=1)
        self.data = serial.Serial(self.data_port_name, self.data_baud, timeout=1)
        print(f"[radar] CLI port: {self.cli_port_name} @ {self.cli_baud}")
        print(f"[radar] Data port: {self.data_port_name} @ {self.data_baud}")

    def send_config(self, config_path: str):
        """发送 chirp 配置到雷达"""
        with open(config_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('%'):
                    continue
                self.cli.write((line + '\n').encode())
                time.sleep(0.05)
                # 读取回显
                ack = self.cli.read(self.cli.in_waiting or 1)
                print(f"[radar] > {line}")
        print("[radar] Config sent.")

    def read_frame(self) -> dict | None:
        """读取一帧数据，返回解析后的字典"""
        # 同步到魔数
        buf = self.data.read(8)
        while buf != MAGIC_WORD:
            buf = buf[1:] + self.data.read(1)
            if len(buf) < 8:
                return None

        # 读取帧头 (40 bytes total, 已读8)
        header_buf = self.data.read(32)
        if len(header_buf) < 32:
            return None

        # 解析帧头
        version, total_packet_len, platform, frame_number, \
            time_cpu_cycles, num_detected_obj, num_tlvs, subframe_number = \
            struct.unpack('<IIIIIIII', header_buf)

        frame = {
            'frame_number': frame_number,
            'num_detected_obj': num_detected_obj,
            'num_tlvs': num_tlvs,
            'tlvs': {}
        }

        # 读取 TLV 数据
        bytes_remaining = total_packet_len - 40
        tlv_data = self.data.read(bytes_remaining)

        offset = 0
        for _ in range(num_tlvs):
            if offset + 8 > len(tlv_data):
                break
            tlv_type, tlv_length = struct.unpack('<II', tlv_data[offset:offset+8])
            offset += 8
            payload = tlv_data[offset:offset+tlv_length]
            offset += tlv_length
            frame['tlvs'][tlv_type] = payload

        return frame

    def parse_detected_points(self, frame: dict) -> np.ndarray | None:
        """解析检测到的目标点 (x, y, z, velocity)"""
        payload = frame['tlvs'].get(TLV_DETECTED_POINTS)
        if payload is None or len(payload) < 4:
            return None

        # 前4字节: 描述符 (numObj already known)
        num_points = frame['num_detected_obj']
        points = []
        offset = 4  # skip descriptor header
        for _ in range(num_points):
            if offset + 16 > len(payload):
                break
            x, y, z, vel = struct.unpack('<ffff', payload[offset:offset+16])
            points.append([x, y, z, vel])
            offset += 16

        return np.array(points) if points else None

    def close(self):
        if self.cli:
            self.cli.close()
        if self.data:
            self.data.close()


def main():
    parser = argparse.ArgumentParser(description='IWR6843ISK Serial Reader')
    parser.add_argument('--cli', required=True, help='CLI serial port (e.g. COM3)')
    parser.add_argument('--data', required=True, help='Data serial port (e.g. COM4)')
    parser.add_argument('--config', required=True, help='Chirp config file path')
    parser.add_argument('--frames', type=int, default=100, help='Number of frames to capture')
    args = parser.parse_args()

    reader = IWR6843Reader(args.cli, args.data)
    reader.connect()
    reader.send_config(args.config)

    print(f"\n[radar] Capturing {args.frames} frames...")
    for i in range(args.frames):
        frame = reader.read_frame()
        if frame:
            points = reader.parse_detected_points(frame)
            if points is not None:
                print(f"Frame {frame['frame_number']}: {len(points)} points detected")
                for p in points[:5]:
                    print(f"  x={p[0]:.2f} y={p[1]:.2f} z={p[2]:.2f} v={p[3]:.2f}")
            else:
                print(f"Frame {frame['frame_number']}: no points")

    reader.close()


if __name__ == '__main__':
    main()

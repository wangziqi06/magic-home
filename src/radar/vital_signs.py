"""
IWR6843 Vital Signs 提取

使用 TI 的 Vital Signs demo 固件，从 TLV type 9 提取：
- 呼吸率 (breaths per minute)
- 心率 (beats per minute)
- 呼吸波形
- 心跳波形

前提：IWR6843 需要刷 vital signs demo 固件（mmWave SDK 中提供）
"""

import struct
import numpy as np
from dataclasses import dataclass


@dataclass
class VitalSignsData:
    """一帧生命体征数据"""
    range_bin: int
    breathing_rate: float  # breaths/min
    heart_rate: float      # beats/min
    breathing_waveform: float
    heart_waveform: float
    breathing_confidence: float
    heart_confidence: float


def parse_vital_signs_tlv(payload: bytes) -> VitalSignsData | None:
    """解析 TLV type 9 (Vital Signs) 数据"""
    if len(payload) < 28:
        return None

    # TI Vital Signs TLV 格式:
    # rangeBinIndexMax (uint16), rangeBinIndexPhase (uint16),
    # maxVal (float), processingCyclesOut (uint32),
    # rangeBinStartIndex (uint16), rangeBinEndIndex (uint16),
    # breathingRateEst_FFT (float), breathingRateEst_xCorr (float),
    # breathingRateEst_peakCount (float),
    # heartRateEst_FFT (float), heartRateEst_xCorr (float),
    # heartRateEst_peakCount (float),
    # breathingRateConfidence (float), heartRateConfidence (float),
    # breathingWaveform (float), heartWaveform (float)

    try:
        fields = struct.unpack('<HHfIHHffffff ff ff', payload[:64])
        return VitalSignsData(
            range_bin=fields[0],
            breathing_rate=fields[6],     # FFT estimate
            heart_rate=fields[9],         # FFT estimate
            breathing_waveform=fields[14],
            heart_waveform=fields[15],
            breathing_confidence=fields[12],
            heart_confidence=fields[13],
        )
    except struct.error:
        return None


class VitalSignsTracker:
    """生命体征追踪器，带滑动窗口平滑"""

    def __init__(self, window_size: int = 30):
        self.window_size = window_size
        self.breathing_history = []
        self.heart_history = []

    def update(self, data: VitalSignsData) -> dict:
        """更新并返回平滑后的生命体征"""
        if data.breathing_confidence > 0.5:
            self.breathing_history.append(data.breathing_rate)
            if len(self.breathing_history) > self.window_size:
                self.breathing_history.pop(0)

        if data.heart_confidence > 0.5:
            self.heart_history.append(data.heart_rate)
            if len(self.heart_history) > self.window_size:
                self.heart_history.pop(0)

        return {
            'breathing_rate': np.median(self.breathing_history) if self.breathing_history else 0,
            'heart_rate': np.median(self.heart_history) if self.heart_history else 0,
            'breathing_confidence': data.breathing_confidence,
            'heart_confidence': data.heart_confidence,
            'raw_breathing': data.breathing_rate,
            'raw_heart': data.heart_rate,
        }

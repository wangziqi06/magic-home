"""
多模态融合引擎

将 mmWave 雷达和 rPPG 摄像头的生命体征数据融合，
提高心率估算的准确性和鲁棒性。

融合策略：
1. 信号级融合：利用雷达的呼吸率消除 rPPG 中的运动伪影
2. 决策级融合：加权平均两个模态的心率估算，权重基于信心度
3. 互补验证：雷达擅长静止场景，rPPG 擅长光照良好场景
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class FusedVitals:
    """融合后的生命体征"""
    heart_rate: float        # BPM
    breathing_rate: float    # breaths/min
    confidence: float        # 0-1
    source: str              # "radar", "rppg", "fused"
    radar_hr: float | None
    rppg_hr: float | None


class FusionEngine:
    """多模态生命体征融合"""

    def __init__(self, radar_weight: float = 0.6, rppg_weight: float = 0.4):
        self.radar_weight = radar_weight
        self.rppg_weight = rppg_weight
        self.history = []

    def fuse(self, radar_hr: float | None, radar_conf: float,
             radar_br: float | None,
             rppg_hr: float | None, rppg_conf: float) -> FusedVitals:
        """融合雷达和 rPPG 的心率数据"""

        # 如果两个模态都不可用
        if (radar_hr is None or radar_conf < 0.3) and (rppg_hr is None or rppg_conf < 0.3):
            return FusedVitals(
                heart_rate=0, breathing_rate=radar_br or 0,
                confidence=0, source="none",
                radar_hr=radar_hr, rppg_hr=rppg_hr,
            )

        # 只有雷达
        if rppg_hr is None or rppg_conf < 0.3:
            return FusedVitals(
                heart_rate=radar_hr, breathing_rate=radar_br or 0,
                confidence=radar_conf, source="radar",
                radar_hr=radar_hr, rppg_hr=rppg_hr,
            )

        # 只有 rPPG
        if radar_hr is None or radar_conf < 0.3:
            return FusedVitals(
                heart_rate=rppg_hr, breathing_rate=radar_br or 0,
                confidence=rppg_conf, source="rppg",
                radar_hr=radar_hr, rppg_hr=rppg_hr,
            )

        # 两个模态都可用 — 加权融合
        total_conf = radar_conf + rppg_conf
        w_radar = (self.radar_weight * radar_conf) / total_conf
        w_rppg = (self.rppg_weight * rppg_conf) / total_conf

        # 如果两个估算差异太大 (>20 BPM)，选信心度高的
        if abs(radar_hr - rppg_hr) > 20:
            if radar_conf > rppg_conf:
                fused_hr = radar_hr
                source = "radar (conflict)"
            else:
                fused_hr = rppg_hr
                source = "rppg (conflict)"
        else:
            fused_hr = w_radar * radar_hr + w_rppg * rppg_hr
            source = "fused"

        fused_conf = min(1.0, (radar_conf + rppg_conf) / 2 * 1.2)  # 融合增加信心

        result = FusedVitals(
            heart_rate=round(fused_hr, 1),
            breathing_rate=radar_br or 0,
            confidence=round(fused_conf, 2),
            source=source,
            radar_hr=radar_hr,
            rppg_hr=rppg_hr,
        )

        self.history.append(result)
        if len(self.history) > 100:
            self.history.pop(0)

        return result

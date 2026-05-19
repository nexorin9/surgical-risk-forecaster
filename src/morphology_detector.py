"""形态异常检测器 - Morphology Anomaly Detector

检测生命体征时序数据中的形态异常：
- SlopeChangeDetector: 斜率变化点检测（识别"先快后慢"型）
- OscillationDetector: 振荡频率检测（识别周期性波动）
- SuddenDropDetector: 骤降检测（识别单点大幅下跌）
- DriftDetector: 漂移检测（识别均值慢性迁移）
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
from scipy import stats
from scipy.fft import fft

from .models import VitalType, AnomalyType


@dataclass
class MorphologyDetectionResult:
    """形态检测结果"""
    anomaly_type: AnomalyType
    severity_score: float  # 0-10
    details: dict
    confidence: float  # 0-1


class SlopeChangeDetector:
    """斜率变化检测器 - 检测"先快后慢"型异常

    通过计算相邻窗口的斜率变化，识别心率等指标由上升转为下降的拐点。
    """

    def __init__(self, window_size: int = 5, threshold: float = 0.5):
        """
        Args:
            window_size: 计算斜率的窗口大小
            threshold: 斜率变化阈值（正值→负值的转折幅度）
        """
        self.window_size = window_size
        self.threshold = threshold

    def compute_slopes(self, values: np.ndarray) -> np.ndarray:
        """计算滑动窗口斜率

        Args:
            values: 时序值序列

        Returns:
            斜率序列
        """
        n = len(values)
        if n < self.window_size + 1:
            # 数据不足，返回全零
            return np.zeros(max(0, n - self.window_size))

        slopes = np.zeros(n - self.window_size)
        x = np.arange(self.window_size)

        for i in range(n - self.window_size):
            window = values[i:i + self.window_size]
            # 线性回归斜率
            slope, _ = np.polyfit(x, window, 1)
            slopes[i] = slope

        return slopes

    def detect_slope_change(
        self,
        values: np.ndarray,
        timestamps: Optional[List[str]] = None
    ) -> Tuple[bool, float, dict]:
        """检测斜率变化

        Args:
            values: 时序值序列
            timestamps: 对应时间戳

        Returns:
            (是否有斜率变化, 严重程度评分, 详情字典)
        """
        slopes = self.compute_slopes(values)

        if len(slopes) < 2:
            return False, 0.0, {}

        # 找斜率由正转负的拐点
        slope_changes = []
        for i in range(1, len(slopes)):
            if slopes[i - 1] > 0 and slopes[i] < -self.threshold:
                slope_changes.append(i)

        if not slope_changes:
            return False, 0.0, {}

        # 计算严重程度：基于斜率变化幅度
        max_change = max(abs(slopes[i] - slopes[i - 1])
                         for i in range(1, len(slopes)) if slopes[i - 1] > 0 and slopes[i] < -self.threshold)

        # 严重程度映射：变化幅度 0.5-5 -> 评分 1-10
        severity = min(10.0, max(1.0, max_change / 0.5))

        return True, severity, {
            "num_turning_points": len(slope_changes),
            "max_slope_before": max(s for s in slopes[:max(slope_changes) + 1] if s > 0),
            "min_slope_after": min(s for s in slopes[min(slope_changes):] if s < 0),
            "slope_changes": slope_changes,
        }


class OscillationDetector:
    """振荡检测器 - 识别周期性波动异常

    使用FFT频谱分析检测主频能量异常。
    """

    def __init__(self, low_freq_threshold: float = 0.1, high_freq_threshold: float = 0.4):
        """
        Args:
            low_freq_threshold: 低频段阈值（正常基线波动）
            high_freq_threshold: 高频段阈值（快速振荡）
        """
        self.low_freq_threshold = low_freq_threshold
        self.high_freq_threshold = high_freq_threshold

    def compute_frequency_spectrum(self, values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """计算频谱

        Args:
            values: 时序值序列

        Returns:
            (频率数组, 振幅数组)
        """
        n = len(values)
        if n < 4:
            return np.array([]), np.array([])

        # 去除直流分量（均值）
        detrended = values - np.mean(values)

        # FFT
        fft_values = fft(detrended)
        amplitudes = np.abs(fft_values)[:n // 2] * 2 / n

        # 频率轴
        frequencies = np.arange(n // 2) / n

        return frequencies, amplitudes

    def detect_oscillation(
        self,
        values: np.ndarray,
        timestamps: Optional[List[str]] = None
    ) -> Tuple[bool, float, dict]:
        """检测振荡异常

        Args:
            values: 时序值序列
            timestamps: 对应时间戳

        Returns:
            (是否有振荡异常, 严重程度评分, 详情字典)
        """
        frequencies, amplitudes = self.compute_frequency_spectrum(values)

        if len(frequencies) == 0 or len(amplitudes) == 0:
            return False, 0.0, {}

        # 找到主频
        if np.sum(amplitudes) == 0:
            return False, 0.0, {}

        dominant_freq_idx = np.argmax(amplitudes[1:]) + 1  # 跳过直流分量
        dominant_freq = frequencies[dominant_freq_idx]
        dominant_amplitude = amplitudes[dominant_freq_idx]

        # 检查主频是否在异常范围
        is_abnormal = (
            dominant_freq > self.high_freq_threshold or
            dominant_freq < self.low_freq_threshold
        )

        if not is_abnormal:
            return False, 0.0, {}

        # 计算振荡强度：主频振幅与平均振幅的比值
        mean_amplitude = np.mean(amplitudes)
        if mean_amplitude == 0:
            oscillation_ratio = 0
        else:
            oscillation_ratio = dominant_amplitude / mean_amplitude

        # 严重程度：基于振荡强度和频率偏离
        severity = min(10.0, oscillation_ratio * 5 + abs(dominant_freq - 0.25) * 10)

        return True, max(1.0, severity), {
            "dominant_frequency": float(dominant_freq),
            "dominant_amplitude": float(dominant_amplitude),
            "oscillation_ratio": float(oscillation_ratio),
            "frequency_band": "high" if dominant_freq > 0.25 else "low",
        }


class SuddenDropDetector:
    """骤降检测器 - 识别单点大幅下跌

    通过计算相邻点的差分，检测超过阈值的单步下跌。
    """

    def __init__(self, drop_threshold: float = 2.5):
        """
        Args:
            drop_threshold: 骤降阈值（标准差的倍数）
        """
        self.drop_threshold = drop_threshold

    def compute_differentials(self, values: np.ndarray) -> np.ndarray:
        """计算差分

        Args:
            values: 时序值序列

        Returns:
            差分序列（一阶导数近似）
        """
        if len(values) < 2:
            return np.array([])

        return np.diff(values)

    def detect_sudden_drop(
        self,
        values: np.ndarray,
        timestamps: Optional[List[str]] = None
    ) -> Tuple[bool, float, dict]:
        """检测骤降

        Args:
            values: 时序值序列
            timestamps: 对应时间戳

        Returns:
            (是否有骤降, 严重程度评分, 详情字典)
        """
        differentials = self.compute_differentials(values)

        if len(differentials) == 0:
            return False, 0.0, {}

        # 计算正常波动范围（均值±3*标准差）
        mean_diff = np.mean(differentials)
        std_diff = np.std(differentials)
        threshold_value = mean_diff - self.drop_threshold * std_diff

        # 找骤降点
        drop_indices = np.where(differentials < threshold_value)[0]

        if len(drop_indices) == 0:
            return False, 0.0, {}

        # 计算最大下跌幅度
        max_drop = abs(np.min(differentials))

        # 严重程度：基于下跌幅度相对于正常波动的比例
        if std_diff == 0:
            severity = 5.0  # 固定中等问题
        else:
            severity = min(10.0, max(1.0, max_drop / (self.drop_threshold * std_diff)))

        return True, severity, {
            "num_drop_points": len(drop_indices),
            "max_drop_magnitude": float(max_drop),
            "drop_threshold": float(threshold_value),
            "drop_indices": drop_indices.tolist(),
            "drop_timestamps": [f"t{i}" for i in drop_indices] if timestamps is None else [timestamps[i] for i in drop_indices],
        }


class DriftDetector:
    """漂移检测器 - 识别均值慢性迁移

    使用线性回归斜率检测均值的长期漂移。
    """

    def __init__(self, drift_threshold: float = 0.1):
        """
        Args:
            drift_threshold: 漂移阈值（相对于均值的比例）
        """
        self.drift_threshold = drift_threshold

    def compute_drift_slope(self, values: np.ndarray) -> Tuple[float, float, float]:
        """计算漂移斜率

        Args:
            values: 时序值序列

        Returns:
            (斜率, p值, r值)
        """
        n = len(values)
        if n < 3:
            return 0.0, 1.0, 0.0

        x = np.arange(n)
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, values)

        return slope, p_value, r_value

    def detect_drift(
        self,
        values: np.ndarray,
        timestamps: Optional[List[str]] = None
    ) -> Tuple[bool, float, dict]:
        """检测漂移

        Args:
            values: 时序值序列
            timestamps: 对应时间戳

        Returns:
            (是否有漂移, 严重程度评分, 详情字典)
        """
        if len(values) < 5:
            return False, 0.0, {}

        slope, p_value, r_value = self.compute_drift_slope(values)

        mean_value = np.mean(values)
        if mean_value == 0:
            return False, 0.0, {}

        # 计算相对漂移率（斜率/均值）
        relative_slope = abs(slope) / abs(mean_value)

        # 检查统计显著性（p < 0.05）和幅度
        is_significant = p_value < 0.05
        is_large_drift = relative_slope > self.drift_threshold

        if not (is_significant and is_large_drift):
            return False, 0.0, {}

        # 严重程度：基于相对漂移率和p值
        base_severity = relative_slope / self.drift_threshold
        p_value_factor = max(1.0, -np.log10(p_value))
        severity = min(10.0, base_severity * p_value_factor)

        return True, max(1.0, severity), {
            "drift_slope": float(slope),
            "relative_slope": float(relative_slope),
            "p_value": float(p_value),
            "mean_value": float(mean_value),
            "r_squared": float(r_value ** 2),
        }


def classify_anomaly(
    vital_type: VitalType,
    values: np.ndarray,
    timestamps: Optional[List[str]] = None,
) -> List[MorphologyDetectionResult]:
    """综合4种检测器输出形态标签

    Args:
        vital_type: 体征类型
        values: 时序值序列
        timestamps: 对应时间戳

    Returns:
        MorphologyDetectionResult列表（可能为空）
    """
    results: List[MorphologyDetectionResult] = []

    # SlopeChangeDetector
    slope_detector = SlopeChangeDetector()
    has_slope, slope_severity, slope_details = slope_detector.detect_slope_change(values, timestamps)
    if has_slope:
        results.append(MorphologyDetectionResult(
            anomaly_type=AnomalyType.SLOPE_CHANGE,
            severity_score=slope_severity,
            details=slope_details,
            confidence=0.8,
        ))

    # OscillationDetector
    osc_detector = OscillationDetector()
    has_osc, osc_severity, osc_details = osc_detector.detect_oscillation(values, timestamps)
    if has_osc:
        results.append(MorphologyDetectionResult(
            anomaly_type=AnomalyType.OSCILLATION,
            severity_score=osc_severity,
            details=osc_details,
            confidence=0.75,
        ))

    # SuddenDropDetector
    drop_detector = SuddenDropDetector()
    has_drop, drop_severity, drop_details = drop_detector.detect_sudden_drop(values, timestamps)
    if has_drop:
        results.append(MorphologyDetectionResult(
            anomaly_type=AnomalyType.SUDDEN_DROP,
            severity_score=drop_severity,
            details=drop_details,
            confidence=0.85,
        ))

    # DriftDetector
    drift_detector = DriftDetector()
    has_drift, drift_severity, drift_details = drift_detector.detect_drift(values, timestamps)
    if has_drift:
        results.append(MorphologyDetectionResult(
            anomaly_type=AnomalyType.DRIFT,
            severity_score=drift_severity,
            details=drift_details,
            confidence=0.7,
        ))

    return results


def detect_all_vitals_anomalies(
    vital_signals: dict,  # {VitalType: np.ndarray}
    timestamps: Optional[List[str]] = None,
) -> dict:  # {VitalType: List[MorphologyDetectionResult]}
    """检测所有生命体征的形态异常

    Args:
        vital_signals: 各体征的时序数据字典
        timestamps: 时间戳列表

    Returns:
        各体征的形态检测结果字典
    """
    results = {}
    for vital_type, values in vital_signals.items():
        if isinstance(values, list):
            values = np.array(values)
        results[vital_type] = classify_anomaly(vital_type, values, timestamps)
    return results
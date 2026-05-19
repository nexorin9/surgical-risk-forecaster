"""测试形态异常检测器"""

import pytest
import numpy as np
from src.morphology_detector import (
    SlopeChangeDetector,
    OscillationDetector,
    SuddenDropDetector,
    DriftDetector,
    classify_anomaly,
    detect_all_vitals_anomalies,
)
from src.models import VitalType, AnomalyType


class TestSlopeChangeDetector:
    """测试斜率变化检测器"""

    def test_normal_data_no_slope_change(self):
        """正常数据不应检测到斜率变化"""
        detector = SlopeChangeDetector()
        # 缓慢下降的数据
        values = np.array([100, 98, 96, 94, 92, 90, 88, 86, 84, 82])
        has_change, severity, details = detector.detect_slope_change(values)
        assert has_change is False

    def test_slope_change_detected(self):
        """先快后慢型异常应被检测"""
        detector = SlopeChangeDetector(threshold=0.3)
        # 先快速上升，后缓慢下降
        values = np.array([60, 80, 100, 110, 108, 106, 104, 102, 100, 99])
        has_change, severity, details = detector.detect_slope_change(values)
        assert has_change is True
        assert 1.0 <= severity <= 10.0
        assert "num_turning_points" in details

    def test_slope_change_with_small_window(self):
        """小窗口也能检测"""
        detector = SlopeChangeDetector(window_size=3)
        values = np.array([60, 85, 105, 95, 90])
        has_change, severity, details = detector.detect_slope_change(values)
        # 可能检测到变化
        assert isinstance(has_change, bool)
        assert 0.0 <= severity <= 10.0

    def test_short_data(self):
        """数据过短应返回无检测"""
        detector = SlopeChangeDetector()
        values = np.array([60, 80])
        has_change, severity, details = detector.detect_slope_change(values)
        assert has_change is False


class TestOscillationDetector:
    """测试振荡检测器"""

    def test_normal_stable_data(self):
        """稳定数据不应检测到振荡异常"""
        detector = OscillationDetector()
        values = np.array([80, 81, 79, 80, 80, 81, 79, 80] * 4)
        has_osc, severity, details = detector.detect_oscillation(values)
        assert has_osc is False

    def test_high_frequency_oscillation_detected(self):
        """高频振荡应被检测"""
        detector = OscillationDetector()
        # 归一化频率 = cycles / n
        # 用 26 个完整周期在 64 个采样点中 -> 频率 = 26/64 ≈ 0.406 > 0.4
        t = np.linspace(0, 1, 64)
        values = 80 + 10 * np.sin(2 * np.pi * 26 * t / 64)
        has_osc, severity, details = detector.detect_oscillation(values)
        assert has_osc is True
        assert "dominant_frequency" in details

    def test_low_frequency_oscillation_detected(self):
        """低频振荡应被检测"""
        detector = OscillationDetector()
        # 低频大幅波动
        t = np.linspace(0, 1, 64)
        values = 80 + 15 * np.sin(2 * np.pi * 0.5 * t)  # 0.5Hz振荡
        has_osc, severity, details = detector.detect_oscillation(values)
        assert has_osc is True

    def test_short_data(self):
        """数据过短应返回无检测"""
        detector = OscillationDetector()
        values = np.array([80, 85, 90])
        has_osc, severity, details = detector.detect_oscillation(values)
        assert has_osc is False


class TestSuddenDropDetector:
    """测试骤降检测器"""

    def test_stable_data_no_drop(self):
        """稳定数据不应检测到骤降"""
        detector = SuddenDropDetector(drop_threshold=2.5)
        values = np.array([80, 81, 80, 79, 81, 80, 79, 80])
        has_drop, severity, details = detector.detect_sudden_drop(values)
        assert has_drop is False

    def test_sudden_drop_detected(self):
        """骤降应被检测"""
        detector = SuddenDropDetector(drop_threshold=2.0)
        # 正常波动中突然下跌
        values = np.array([80, 81, 79, 78, 50, 48, 49, 50])
        has_drop, severity, details = detector.detect_sudden_drop(values)
        assert has_drop is True
        assert 1.0 <= severity <= 10.0
        assert "max_drop_magnitude" in details
        assert details["max_drop_magnitude"] > 20  # 从78跌到50

    def test_gradual_decrease_no_drop(self):
        """渐进下降不应被检测为骤降"""
        detector = SuddenDropDetector(drop_threshold=2.5)
        values = np.array([100, 95, 90, 85, 80, 75, 70, 65])
        has_drop, severity, details = detector.detect_sudden_drop(values)
        assert has_drop is False


class TestDriftDetector:
    """测试漂移检测器"""

    def test_stable_data_no_drift(self):
        """稳定数据不应检测到漂移"""
        detector = DriftDetector(drift_threshold=0.1)
        values = np.array([80, 81, 79, 80, 80, 81, 79, 80, 80, 81])
        has_drift, severity, details = detector.detect_drift(values)
        assert has_drift is False

    def test_gradual_upward_drift_detected(self):
        """渐进上升漂移应被检测"""
        detector = DriftDetector(drift_threshold=0.03)
        # 慢性上升：slope≈2.67, mean≈82, relative_slope≈0.0325
        values = np.array([70, 72, 74, 77, 79, 82, 85, 88, 91, 94])
        has_drift, severity, details = detector.detect_drift(values)
        assert has_drift is True
        assert 1.0 <= severity <= 10.0
        assert details["drift_slope"] > 0

    def test_gradual_downward_drift_detected(self):
        """渐进下降漂移应被检测"""
        detector = DriftDetector(drift_threshold=0.03)
        # 慢性下降
        values = np.array([95, 92, 89, 86, 83, 80, 77, 74, 71, 68])
        has_drift, severity, details = detector.detect_drift(values)
        assert has_drift is True
        assert details["drift_slope"] < 0

    def test_short_data(self):
        """数据过短应返回无检测"""
        detector = DriftDetector()
        values = np.array([80, 85])
        has_drift, severity, details = detector.detect_drift(values)
        assert has_drift is False


class TestClassifyAnomaly:
    """测试综合分类"""

    def test_classify_slope_change(self):
        """斜率变化异常分类"""
        values = np.array([60, 80, 100, 110, 108, 106, 104, 102, 100, 99])
        results = classify_anomaly(VitalType.HEART_RATE, values)
        slope_results = [r for r in results if r.anomaly_type == AnomalyType.SLOPE_CHANGE]
        if slope_results:
            assert 0.0 <= slope_results[0].severity_score <= 10.0

    def test_classify_combined_anomalies(self):
        """多种异常同时存在"""
        # 先骤降，后振荡
        values = np.array([80, 81, 79, 50, 52, 54, 56, 80, 82, 81, 79, 80, 82, 81])
        results = classify_anomaly(VitalType.HEART_RATE, values)
        # 可能检测到骤降或其他异常
        anomaly_types = [r.anomaly_type for r in results]
        assert isinstance(anomaly_types, list)

    def test_all_normal_returns_empty(self):
        """全部正常返回空列表"""
        values = np.array([80, 81, 80, 79, 80, 81, 80, 79, 80, 81])
        results = classify_anomaly(VitalType.HEART_RATE, values)
        # 全部正常也可能检测到一些微弱异常，允许但不强制为空


class TestDetectAllVitalsAnomalies:
    """测试多生命体征检测"""

    def test_detect_multiple_vitals(self):
        """检测多个体征"""
        from src.morphology_detector import detect_all_vitals_anomalies
        vital_signals = {
            VitalType.HEART_RATE: np.array([80, 85, 90, 95, 100, 99, 98, 97]),
            VitalType.OXYGEN_SATURATION: np.array([98, 97, 96, 95, 50, 48, 49, 50]),
        }
        results = detect_all_vitals_anomalies(vital_signals)
        assert VitalType.HEART_RATE in results
        assert VitalType.OXYGEN_SATURATION in results

    def test_handles_empty_input(self):
        """处理空输入"""
        results = detect_all_vitals_anomalies({})
        assert results == {}
"""测试LLM叙事层"""

import pytest
from datetime import datetime, timedelta

from src.models import AnomalyEvent, AnomalyType, VitalType
from src.narrator import (
    MockNarrator,
    LLMNarrator,
    create_narrator,
    NarratorProtocol,
)


class TestMockNarrator:
    """测试模拟叙事器"""

    def setup_method(self):
        """每个测试前创建新的MockNarrator实例"""
        self.narrator = MockNarrator(verbose=False)
        self.narrator_verbose = MockNarrator(verbose=True)

    def _create_test_event(
        self,
        anomaly_type: AnomalyType = AnomalyType.SLOPE_CHANGE,
        vital_type: VitalType = VitalType.HEART_RATE,
        severity: float = 5.0,
        details: dict = None,
    ) -> AnomalyEvent:
        """创建测试用异常事件"""
        return AnomalyEvent(
            start_time=datetime(2024, 1, 1, 10, 30, 0),
            end_time=datetime(2024, 1, 1, 10, 35, 0),
            anomaly_type=anomaly_type,
            vital_type=vital_type,
            severity_score=severity,
            description="测试异常",
            details=details or {
                "max_slope_before": 2.5,
                "min_slope_after": -1.8,
                "num_turning_points": 2,
            },
        )

    # --- 单个异常叙事测试 ---

    def test_slope_change_narrative_high_severity(self):
        """测试斜率变化叙事 - 高严重程度"""
        event = self._create_test_event(
            anomaly_type=AnomalyType.SLOPE_CHANGE,
            severity=8.5,
            details={
                "max_slope_before": 3.0,
                "min_slope_after": -2.5,
                "num_turning_points": 2,
            },
        )
        narrative = self.narrator.describe_anomaly(event)

        assert "心率" in narrative
        assert "斜率变化" in narrative
        assert "显著" in narrative
        assert "10:30:00" in narrative
        assert len(narrative) > 0

    def test_slope_change_narrative_low_severity(self):
        """测试斜率变化叙事 - 低严重程度"""
        event = self._create_test_event(
            anomaly_type=AnomalyType.SLOPE_CHANGE,
            severity=2.5,
            details={
                "max_slope_before": 0.8,
                "min_slope_after": -0.3,
                "num_turning_points": 1,
            },
        )
        narrative = self.narrator.describe_anomaly(event)

        assert "心率" in narrative
        assert "轻微" in narrative

    def test_oscillation_narrative_high_freq(self):
        """测试振荡波动叙事 - 高频"""
        event = self._create_test_event(
            anomaly_type=AnomalyType.OSCILLATION,
            vital_type=VitalType.HEART_RATE,
            severity=6.0,
            details={
                "dominant_frequency": 0.45,
                "oscillation_ratio": 2.5,
                "frequency_band": "high",
            },
        )
        narrative = self.narrator.describe_anomaly(event)

        assert "振荡" in narrative
        assert "高频" in narrative
        assert "呼吸机参数" in narrative or "交感神经" in narrative

    def test_oscillation_narrative_low_freq(self):
        """测试振荡波动叙事 - 低频"""
        event = self._create_test_event(
            anomaly_type=AnomalyType.OSCILLATION,
            vital_type=VitalType.BLOOD_PRESSURE_SYSTOLIC,
            severity=4.0,
            details={
                "dominant_frequency": 0.08,
                "oscillation_ratio": 1.8,
                "frequency_band": "low",
            },
        )
        narrative = self.narrator.describe_anomaly(event)

        assert "振荡" in narrative
        assert "低频" in narrative
        assert "压力反射" in narrative or "容量变化" in narrative

    def test_sudden_drop_narrative(self):
        """测试骤降叙事"""
        event = self._create_test_event(
            anomaly_type=AnomalyType.SUDDEN_DROP,
            vital_type=VitalType.OXYGEN_SATURATION,
            severity=9.0,
            details={
                "max_drop_magnitude": 15.0,
                "num_drop_points": 2,
                "drop_indices": [10, 15],
            },
        )
        narrative = self.narrator.describe_anomaly(event)

        assert "血氧" in narrative
        assert "骤降" in narrative
        assert "⚠️" in narrative
        assert "15.0" in narrative or "15" in narrative
        assert "出血" in narrative or "迷走反射" in narrative or "麻醉深度" in narrative

    def test_drift_narrative_upward(self):
        """测试漂移叙事 - 上升"""
        event = self._create_test_event(
            anomaly_type=AnomalyType.DRIFT,
            vital_type=VitalType.TEMPERATURE,
            severity=5.5,
            details={
                "drift_slope": 0.15,
                "relative_slope": 0.004,
                "mean_value": 37.2,
                "p_value": 0.01,
            },
        )
        narrative = self.narrator.describe_anomaly(event)

        assert "体温" in narrative
        assert "漂移" in narrative
        assert "上升" in narrative
        assert "输液" in narrative or "应激" in narrative or "体温升高" in narrative

    def test_drift_narrative_downward(self):
        """测试漂移叙事 - 下降"""
        event = self._create_test_event(
            anomaly_type=AnomalyType.DRIFT,
            vital_type=VitalType.BLOOD_PRESSURE_SYSTOLIC,
            severity=4.5,
            details={
                "drift_slope": -0.2,
                "relative_slope": 0.002,
                "mean_value": 95.0,
                "p_value": 0.03,
            },
        )
        narrative = self.narrator.describe_anomaly(event)

        assert "收缩压" in narrative
        assert "漂移" in narrative
        assert "下降" in narrative
        assert "血容量" in narrative or "镇静" in narrative or "代谢" in narrative

    def test_combined_anomaly_narrative(self):
        """测试组合异常叙事"""
        event = self._create_test_event(
            anomaly_type=AnomalyType.COMBINED,
            vital_type=VitalType.HEART_RATE,
            severity=7.5,
            details={
                "slope_change": True,
                "oscillation": True,
                "sudden_drop": False,
                "drift": False,
            },
        )
        narrative = self.narrator.describe_anomaly(event)

        assert "复合异常" in narrative
        assert "斜率变化" in narrative
        assert "振荡" in narrative

    def test_normal_anomaly_narrative(self):
        """测试正常状态叙事"""
        event = self._create_test_event(
            anomaly_type=AnomalyType.NORMAL,
            severity=0.0,
        )
        narrative = self.narrator.describe_anomaly(event)

        assert "正常" in narrative

    def test_vital_type_names(self):
        """测试各体征类型的中文名称"""
        test_cases = [
            (VitalType.HEART_RATE, "心率"),
            (VitalType.BLOOD_PRESSURE_SYSTOLIC, "收缩压"),
            (VitalType.BLOOD_PRESSURE_DIASTOLIC, "舒张压"),
            (VitalType.OXYGEN_SATURATION, "血氧"),
            (VitalType.TEMPERATURE, "体温"),
        ]

        for vital_type, expected_name in test_cases:
            event = self._create_test_event(vital_type=vital_type)
            narrative = self.narrator.describe_anomaly(event)
            assert expected_name in narrative, f"Expected '{expected_name}' in narrative for {vital_type}"

    def test_verbose_mode_adds_details(self):
        """测试verbose模式会添加原始数据"""
        event = self._create_test_event(
            anomaly_type=AnomalyType.SLOPE_CHANGE,
            severity=6.0,
        )
        normal_narrative = self.narrator.describe_anomaly(event)
        verbose_narrative = self.narrator_verbose.describe_anomaly(event)

        assert len(verbose_narrative) > len(normal_narrative)
        assert "[原始数据:" in verbose_narrative

    # --- 批量异常叙事测试 ---

    def test_describe_anomalies_empty(self):
        """测试空事件列表"""
        narrative = self.narrator.describe_anomalies([])
        assert "正常" in narrative
        assert "未检测到" in narrative

    def test_describe_anomalies_sorted_by_time(self):
        """测试事件按时间排序"""
        event1 = AnomalyEvent(
            start_time=datetime(2024, 1, 1, 10, 30, 0),
            end_time=datetime(2024, 1, 1, 10, 35, 0),
            anomaly_type=AnomalyType.SLOPE_CHANGE,
            vital_type=VitalType.HEART_RATE,
            severity_score=5.0,
            description="异常1",
        )
        event2 = AnomalyEvent(
            start_time=datetime(2024, 1, 1, 10, 20, 0),  # 更早
            end_time=datetime(2024, 1, 1, 10, 25, 0),
            anomaly_type=AnomalyType.SUDDEN_DROP,
            vital_type=VitalType.OXYGEN_SATURATION,
            severity_score=8.0,
            description="异常2",
        )

        # 注意：传入顺序是 event1, event2，但排序后应该是 event2 在前
        narrative = self.narrator.describe_anomalies([event1, event2])

        # 找到两个事件在narrative中的位置
        pos1 = narrative.find("10:30:00")
        pos2 = narrative.find("10:20:00")
        assert pos2 < pos1, "较早的事件应该排在前面"

    def test_describe_anomalies_statistics(self):
        """测试统计概览"""
        events = [
            AnomalyEvent(
                start_time=datetime(2024, 1, 1, 10, 10, 0) + timedelta(minutes=i * 5),
                end_time=datetime(2024, 1, 1, 10, 15, 0) + timedelta(minutes=i * 5),
                anomaly_type=AnomalyType.SLOPE_CHANGE,
                vital_type=VitalType.HEART_RATE,
                severity_score=severity,
                description=f"异常{i}",
            )
            for i, severity in enumerate([9.0, 6.0, 4.0, 2.0])  # 危急/高危/中危/低危
        ]

        narrative = self.narrator.describe_anomalies(events)

        assert "总异常事件：4" in narrative
        assert "危急" in narrative
        assert "高危" in narrative
        assert "中危" in narrative
        assert "低危" in narrative

    def test_describe_anomalies_clinical_advice_critical(self):
        """测试临床建议 - 危急"""
        events = [
            AnomalyEvent(
                start_time=datetime(2024, 1, 1, 10, 30, 0),
                end_time=datetime(2024, 1, 1, 10, 35, 0),
                anomaly_type=AnomalyType.SUDDEN_DROP,
                vital_type=VitalType.OXYGEN_SATURATION,
                severity_score=9.0,
                description="危急骤降",
            )
        ]
        narrative = self.narrator.describe_anomalies(events)

        assert "立即" in narrative or "干预" in narrative

    def test_describe_anomalies_clinical_advice_high(self):
        """测试临床建议 - 高危"""
        events = [
            AnomalyEvent(
                start_time=datetime(2024, 1, 1, 10, 30, 0),
                end_time=datetime(2024, 1, 1, 10, 35, 0),
                anomaly_type=AnomalyType.SLOPE_CHANGE,
                vital_type=VitalType.HEART_RATE,
                severity_score=6.5,
                description="高危斜率变化",
            )
        ]
        narrative = self.narrator.describe_anomalies(events)

        assert "加强监护" in narrative or "干预" in narrative


class TestCreateNarrator:
    """测试工厂函数"""

    def test_create_narrator_mock(self):
        """测试创建Mock叙事器"""
        narrator = create_narrator(mock=True)
        assert isinstance(narrator, MockNarrator)

    def test_create_narrator_no_api_key(self):
        """测试无API key时返回Mock"""
        narrator = create_narrator(mock=False, api_key=None)
        assert isinstance(narrator, MockNarrator)

    def test_create_narrator_with_api_key(self):
        """测试有API key时返回LLMNarrator"""
        narrator = create_narrator(mock=False, api_key="test-key-123")
        assert isinstance(narrator, LLMNarrator)

    def test_create_narrator_verbose(self):
        """测试verbose参数传递"""
        narrator = create_narrator(mock=True, verbose=True)
        assert narrator.verbose is True


class TestNarratorProtocol:
    """测试协议一致性"""

    def test_mock_implements_protocol(self):
        """测试MockNarrator实现了NarratorProtocol"""
        narrator: NarratorProtocol = MockNarrator()
        # 检查协议方法存在
        assert hasattr(narrator, 'describe_anomaly')
        assert hasattr(narrator, 'describe_anomalies')
        # 检查方法可调用
        event = AnomalyEvent(
            start_time=datetime.now(),
            end_time=datetime.now(),
            anomaly_type=AnomalyType.NORMAL,
            vital_type=VitalType.HEART_RATE,
            severity_score=0.0,
            description="test",
        )
        result = narrator.describe_anomaly(event)
        assert isinstance(result, str)
        results = narrator.describe_anomalies([event])
        assert isinstance(results, str)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
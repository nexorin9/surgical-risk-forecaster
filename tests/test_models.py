"""测试核心数据模型"""

from datetime import datetime
import pytest
from src.models import (
    VitalSign, TemporalWindow, AnomalyEvent, VitalType,
    AnomalyType, RiskLevel, PatientMeta, RiskAssessment, EWMAStats
)


class TestVitalSign:
    """测试VitalSign模型"""

    def test_create_vital_sign(self):
        vs = VitalSign(
            timestamp=datetime.now(),
            heart_rate=75.0,
            blood_pressure_systolic=120.0,
            blood_pressure_diastolic=80.0,
            oxygen_saturation=98.0,
            temperature=36.8
        )
        assert vs.heart_rate == 75.0
        assert vs.blood_pressure_systolic == 120.0
        assert vs.oxygen_saturation == 98.0

    def test_get_value(self):
        vs = VitalSign(
            timestamp=datetime.now(),
            heart_rate=80.0,
            blood_pressure_systolic=130.0,
            blood_pressure_diastolic=85.0,
            oxygen_saturation=99.0,
            temperature=37.0
        )
        assert vs.get_value(VitalType.HEART_RATE) == 80.0
        assert vs.get_value(VitalType.OXYGEN_SATURATION) == 99.0
        assert vs.get_value(VitalType.TEMPERATURE) == 37.0


class TestTemporalWindow:
    """测试TemporalWindow模型"""

    def test_create_window(self):
        now = datetime.now()
        window = TemporalWindow(
            start_time=now,
            end_time=datetime.fromtimestamp(now.timestamp() + 300),
            values=[75.0, 76.0, 74.0, 77.0],
            vital_type=VitalType.HEART_RATE
        )
        assert len(window.values) == 4
        assert window.duration_minutes == pytest.approx(5.0, rel=0.1)

    def test_mean_calculation(self):
        now = datetime.now()
        window = TemporalWindow(
            start_time=now,
            end_time=now,
            values=[70.0, 80.0, 90.0],
            vital_type=VitalType.HEART_RATE
        )
        assert window.mean == 80.0

    def test_std_calculation(self):
        now = datetime.now()
        window = TemporalWindow(
            start_time=now,
            end_time=now,
            values=[70.0, 80.0, 90.0],
            vital_type=VitalType.HEART_RATE
        )
        assert window.std > 0


class TestAnomalyEvent:
    """测试AnomalyEvent模型"""

    def test_create_event(self):
        event = AnomalyEvent(
            start_time=datetime.now(),
            end_time=None,
            anomaly_type=AnomalyType.SLOPE_CHANGE,
            vital_type=VitalType.HEART_RATE,
            severity_score=7.5,
            description="心率先快后慢"
        )
        assert event.anomaly_type == AnomalyType.SLOPE_CHANGE
        assert event.severity_score == 7.5

    def test_to_dict(self):
        now = datetime.now()
        event = AnomalyEvent(
            start_time=now,
            end_time=None,
            anomaly_type=AnomalyType.SUDDEN_DROP,
            vital_type=VitalType.OXYGEN_SATURATION,
            severity_score=9.0,
            description="血氧骤降"
        )
        d = event.to_dict()
        assert d["anomaly_type"] == "sudden_drop"
        assert d["severity_score"] == 9.0


class TestPatientMeta:
    """测试PatientMeta模型"""

    def test_create_meta(self):
        meta = PatientMeta(
            patient_id="P12345",
            surgery_type="腹腔镜胆囊切除术",
            anesthesia_method="全麻",
            bmi=24.5,
            comorbidities=["高血压", "糖尿病"]
        )
        assert meta.patient_id == "P12345"
        assert len(meta.comorbidities) == 2


class TestRiskAssessment:
    """测试RiskAssessment模型"""

    def test_create_assessment(self):
        now = datetime.now()
        event = AnomalyEvent(
            start_time=now,
            end_time=None,
            anomaly_type=AnomalyType.DRIFT,
            vital_type=VitalType.BLOOD_PRESSURE_SYSTOLIC,
            severity_score=5.0,
            description="收缩压漂移"
        )
        assessment = RiskAssessment(
            timestamp=now,
            overall_score=65.0,
            risk_level=RiskLevel.MEDIUM,
            component_scores={"heart_rate": 30, "blood_pressure": 65},
            anomaly_events=[event]
        )
        assert assessment.overall_score == 65.0
        assert assessment.risk_level == RiskLevel.MEDIUM
        assert len(assessment.anomaly_events) == 1

    def test_to_dict(self):
        now = datetime.now()
        assessment = RiskAssessment(
            timestamp=now,
            overall_score=80.0,
            risk_level=RiskLevel.HIGH,
            component_scores={},
            anomaly_events=[]
        )
        d = assessment.to_dict()
        assert d["overall_score"] == 80.0
        assert d["risk_level"] == "high"

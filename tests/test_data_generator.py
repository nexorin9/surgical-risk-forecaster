"""测试模拟监护仪数据生成器"""

import pytest
from datetime import datetime, timedelta

from src.data_generator import MonitorDataGenerator, AnomalyInjector, generate_batch
from src.models import VitalType, AnomalyType


class TestMonitorDataGenerator:
    """测试单病人数据生成器"""

    def test_generate_normal_baseline(self):
        """测试正常基线数据生成"""
        gen = MonitorDataGenerator(seed=42)
        hr, sbp, dbp, spo2, temp, timestamps = gen._generate_normal_baseline(60, 60)

        assert len(hr) == 60
        assert len(sbp) == 60
        assert len(dbp) == 60
        assert len(spo2) == 60
        assert len(temp) == 60
        assert len(timestamps) == 60

        # 心率范围检查
        assert 50 <= hr.mean() <= 120

        # 血压范围检查
        assert 80 <= sbp.mean() <= 160
        assert 55 <= dbp.mean() <= 100

        # 血氧范围检查
        assert 90 <= spo2.mean() <= 100

        # 体温范围检查
        assert 35.5 <= temp.mean() <= 37.5

    def test_generate_case_basic(self):
        """测试病例生成基本功能"""
        gen = MonitorDataGenerator(seed=42)
        vital_signs, meta, extra = gen.generate_case(
            duration_minutes=30, interval_seconds=60, inject_anomaly=False
        )

        assert len(vital_signs) == 30
        assert meta.patient_id.startswith("P")
        assert len(meta.surgery_type) > 0
        assert extra["anomaly_injected"] is False

    def test_generate_case_with_anomaly(self):
        """测试带异常的病例生成"""
        gen = MonitorDataGenerator(seed=42)
        vital_signs, meta, extra = gen.generate_case(
            duration_minutes=30, interval_seconds=60, inject_anomaly=True, anomaly_type=AnomalyType.SLOPE_CHANGE
        )

        assert len(vital_signs) == 30
        assert extra["anomaly_injected"] is True
        assert extra["anomaly_type"] == "slope_change"

    def test_reproducibility_with_seed(self):
        """测试种子复现性"""
        gen1 = MonitorDataGenerator(seed=100)
        gen2 = MonitorDataGenerator(seed=100)

        vs1, _, _ = gen1.generate_case(duration_minutes=10, interval_seconds=60)
        vs2, _, _ = gen2.generate_case(duration_minutes=10, interval_seconds=60)

        assert len(vs1) == len(vs2)
        for i in range(len(vs1)):
            assert vs1[i].heart_rate == vs2[i].heart_rate
            assert vs1[i].blood_pressure_systolic == vs2[i].blood_pressure_systolic


class TestAnomalyInjector:
    """测试异常注入器"""

    def test_slope_change_injection(self):
        """测试先快后慢型异常注入"""
        rng = pytest.importorskip("numpy").random.default_rng(42)
        injector = AnomalyInjector(rng)

        values = rng.normal(80, 5, 60)
        timestamps = [datetime(2026, 1, 1, 8, i, 0) for i in range(60)]

        new_values, new_timestamps, details = injector.inject_slope_change(values, timestamps)

        assert len(new_values) == 60
        assert len(new_timestamps) == 60
        assert "change_point_index" in details

    def test_oscillation_injection(self):
        """测试振荡型异常注入"""
        rng = pytest.importorskip("numpy").random.default_rng(42)
        injector = AnomalyInjector(rng)

        values = rng.normal(80, 5, 60)
        timestamps = [datetime(2026, 1, 1, 8, i, 0) for i in range(60)]

        new_values, new_timestamps, details = injector.inject_oscillation(values, timestamps)

        assert len(new_values) == 60
        assert "amplitude" in details
        assert "frequency" in details

    def test_sudden_drop_injection(self):
        """测试骤降型异常注入"""
        rng = pytest.importorskip("numpy").random.default_rng(42)
        injector = AnomalyInjector(rng)

        values = rng.normal(80, 5, 60)
        timestamps = [datetime(2026, 1, 1, 8, i, 0) for i in range(60)]

        new_values, new_timestamps, details = injector.inject_sudden_drop(values, timestamps)

        assert len(new_values) == 60
        assert "drop_point_index" in details
        assert "drop_amount" in details

    def test_drift_injection(self):
        """测试漂移型异常注入"""
        rng = pytest.importorskip("numpy").random.default_rng(42)
        injector = AnomalyInjector(rng)

        values = rng.normal(80, 5, 60)
        timestamps = [datetime(2026, 1, 1, 8, i, 0) for i in range(60)]

        new_values, new_timestamps, details = injector.inject_drift(values, timestamps)

        assert len(new_values) == 60
        assert "drift_direction" in details
        assert "drift_rate" in details


class TestGenerateBatch:
    """测试批量生成"""

    def test_generate_batch_creates_files(self, tmp_path):
        """测试批量生成创建文件"""
        files = generate_batch(n_cases=3, output_dir=str(tmp_path), seed=42, duration_minutes=10)

        assert len(files) == 3
        for f in files:
            import os
            assert os.path.exists(f)
            assert f.endswith(".csv")

    def test_generate_batch_csv_content(self, tmp_path):
        """测试批量生成的CSV内容"""
        import csv

        files = generate_batch(n_cases=2, output_dir=str(tmp_path), seed=42, duration_minutes=10)

        for f in files:
            with open(f, "r", encoding="utf-8") as fp:
                reader = csv.DictReader(fp)
                rows = list(reader)
                assert len(rows) == 10  # 10分钟数据
                # 检查列
                assert "timestamp" in reader.fieldnames
                assert "heart_rate" in reader.fieldnames
                assert "patient_id" in reader.fieldnames
"""模拟监护仪数据生成器 - Simulated Monitor Data Generator"""

import random
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

import numpy as np

from .models import (
    VitalSign,
    VitalType,
    AnomalyType,
    PatientMeta,
)


class AnomalyInjector:
    """异常注入器"""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def inject_slope_change(
        self, values: np.ndarray, timestamps: List[datetime]
    ) -> Tuple[np.ndarray, List[datetime], dict]:
        """先快后慢型：前期快速上升/下降，后期趋于平稳"""
        # 在中间1/3处开始转变
        n = len(values)
        change_point = n // 3
        slope_before = self.rng.uniform(0.8, 1.5)
        slope_after = self.rng.uniform(0.05, 0.2)

        result = values.copy()
        for i in range(change_point, n):
            decay = np.exp(-0.05 * (i - change_point))
            result[i] = result[change_point] + (values[i] - values[change_point]) * (
                slope_after / slope_before
            ) * (1 - decay) + self.rng.normal(0, 0.5)

        details = {
            "change_point_index": change_point,
            "slope_before": slope_before,
            "slope_after": slope_after,
            "change_timestamp": timestamps[change_point].isoformat(),
        }
        return result, timestamps, details

    def inject_oscillation(
        self, values: np.ndarray, timestamps: List[datetime]
    ) -> Tuple[np.ndarray, List[datetime], dict]:
        """振荡型：周期性大幅波动"""
        n = len(values)
        amplitude = self.rng.uniform(8, 15)
        frequency = self.rng.uniform(0.1, 0.3)

        result = values.copy()
        for i in range(n):
            oscillation = amplitude * np.sin(2 * np.pi * frequency * i)
            result[i] = values[i] + oscillation + self.rng.normal(0, 2)

        details = {
            "amplitude": amplitude,
            "frequency": frequency,
            "period": int(1 / frequency) if frequency > 0 else 0,
        }
        return result, timestamps, details

    def inject_sudden_drop(
        self, values: np.ndarray, timestamps: List[datetime]
    ) -> Tuple[np.ndarray, List[datetime], dict]:
        """骤降型：单点大幅下跌后部分恢复"""
        n = len(values)
        drop_point = self.rng.integers(n // 4, 3 * n // 4)
        drop_amount = self.rng.uniform(15, 30)

        result = values.copy()
        result[drop_point] = values[drop_point] - drop_amount

        # 后续2-3点部分恢复但不完全
        recovery_points = self.rng.integers(2, 5)
        for i in range(1, min(recovery_points + 1, n - drop_point)):
            recovery_ratio = self.rng.uniform(0.3, 0.6)
            result[drop_point + i] = (
                result[drop_point] + (values[drop_point] - result[drop_point]) * recovery_ratio
            )

        details = {
            "drop_point_index": drop_point,
            "drop_amount": drop_amount,
            "drop_timestamp": timestamps[drop_point].isoformat(),
        }
        return result, timestamps, details

    def inject_drift(
        self, values: np.ndarray, timestamps: List[datetime]
    ) -> Tuple[np.ndarray, List[datetime], dict]:
        """漂移型：均值慢性迁移"""
        n = len(values)
        drift_direction = self.rng.choice([-1, 1])
        drift_rate = self.rng.uniform(0.3, 0.8)

        result = values.copy()
        for i in range(n):
            drift = drift_direction * drift_rate * (i / n) * 10
            result[i] = values[i] + drift + self.rng.normal(0, 1)

        details = {
            "drift_direction": "up" if drift_direction > 0 else "down",
            "drift_rate": drift_rate,
        }
        return result, timestamps, details


class MonitorDataGenerator:
    """单病人监护仪时序数据生成器"""

    def __init__(self, seed: Optional[int] = None):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.anomaly_injector = AnomalyInjector(self.rng)

    def _generate_normal_baseline(
        self,
        n_points: int,
        interval_seconds: int = 60,
        start_time: Optional[datetime] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[datetime]]:
        """生成正常基线数据

        Returns:
            (hr, sbp, dbp, spo2, temp, timestamps)
        """
        if start_time is None:
            start_time = datetime(2026, 1, 1, 8, 0, 0)

        t = np.arange(n_points)

        # 心率: 60-100bpm 正弦波动 + 噪声
        hr_mean = self.rng.uniform(65, 85)
        hr = hr_mean + 10 * np.sin(2 * np.pi * 0.02 * t) + self.rng.normal(0, 2, n_points)
        hr = np.clip(hr, 50, 120)

        # 收缩压: 90-140mmHg
        sbp_mean = self.rng.uniform(110, 130)
        sbp = sbp_mean + 15 * np.sin(2 * np.pi * 0.015 * t) + self.rng.normal(0, 3, n_points)
        sbp = np.clip(sbp, 80, 160)

        # 舒张压: 60-90mmHg
        dbp_mean = self.rng.uniform(70, 82)
        dbp = dbp_mean + 8 * np.sin(2 * np.pi * 0.015 * t) + self.rng.normal(0, 2, n_points)
        dbp = np.clip(dbp, 55, 100)

        # 血氧饱和度: 95-100%
        spo2_base = self.rng.uniform(96, 99)
        spo2 = spo2_base + self.rng.normal(0, 0.5, n_points)
        spo2 = np.clip(spo2, 90, 100)

        # 体温: 36-37°C
        temp_mean = self.rng.uniform(36.3, 36.8)
        temp = temp_mean + 0.3 * np.sin(2 * np.pi * 0.01 * t) + self.rng.normal(0, 0.1, n_points)
        temp = np.clip(temp, 35.5, 37.5)

        # 时间戳
        timestamps = [start_time + timedelta(seconds=interval_seconds * i) for i in range(n_points)]

        return hr, sbp, dbp, spo2, temp, timestamps

    def _inject_anomaly_single_vital(
        self,
        values: np.ndarray,
        timestamps: List[datetime],
        anomaly_type: AnomalyType,
    ) -> Tuple[np.ndarray, List[datetime], dict]:
        """为单个指标注入异常"""
        if anomaly_type == AnomalyType.SLOPE_CHANGE:
            return self.anomaly_injector.inject_slope_change(values, timestamps)
        elif anomaly_type == AnomalyType.OSCILLATION:
            return self.anomaly_injector.inject_oscillation(values, timestamps)
        elif anomaly_type == AnomalyType.SUDDEN_DROP:
            return self.anomaly_injector.inject_sudden_drop(values, timestamps)
        elif anomaly_type == AnomalyType.DRIFT:
            return self.anomaly_injector.inject_drift(values, timestamps)
        elif anomaly_type == AnomalyType.COMBINED:
            # 组合异常：先振荡，后骤降
            values, timestamps, details = self.anomaly_injector.inject_oscillation(values, timestamps)
            values, timestamps, details2 = self.anomaly_injector.inject_sudden_drop(values, timestamps)
            details.update({"secondary_anomaly": details2})
            return values, timestamps, details
        else:
            return values, timestamps, {}

    def inject_anomaly(
        self,
        vital_signs: List[VitalSign],
        anomaly_type: AnomalyType,
        target_vital: Optional[VitalType] = None,
    ) -> Tuple[List[VitalSign], dict]:
        """向时序数据注入形态异常

        Args:
            vital_signs: 原始时序数据
            anomaly_type: 异常类型
            target_vital: 目标指标（None则随机选择）

        Returns:
            (注入异常后的数据, 异常详情)
        """
        if target_vital is None:
            target_vital = self.rng.choice(
                [
                    VitalType.HEART_RATE,
                    VitalType.BLOOD_PRESSURE_SYSTOLIC,
                    VitalType.OXYGEN_SATURATION,
                ]
            )

        # 提取指定指标的值
        values = np.array([vs.get_value(target_vital) for vs in vital_signs])
        timestamps = [vs.timestamp for vs in vital_signs]

        # 注入异常
        new_values, _, details = self._inject_anomaly_single_vital(
            values, timestamps, anomaly_type
        )

        # 构建新的 VitalSign 列表
        result = []
        for i, vs in enumerate(vital_signs):
            new_vs = VitalSign(
                timestamp=vs.timestamp,
                heart_rate=new_values[i] if target_vital == VitalType.HEART_RATE else vs.heart_rate,
                blood_pressure_systolic=(
                    new_values[i] if target_vital == VitalType.BLOOD_PRESSURE_SYSTOLIC else vs.blood_pressure_systolic
                ),
                blood_pressure_diastolic=(
                    new_values[i] if target_vital == VitalType.BLOOD_PRESSURE_DIASTOLIC else vs.blood_pressure_diastolic
                ),
                oxygen_saturation=(
                    new_values[i] if target_vital == VitalType.OXYGEN_SATURATION else vs.oxygen_saturation
                ),
                temperature=vs.temperature,
            )
            result.append(new_vs)

        details["target_vital"] = target_vital.value
        return result, details

    def generate_case(
        self,
        duration_minutes: int = 120,
        interval_seconds: int = 60,
        inject_anomaly: bool = False,
        anomaly_type: Optional[AnomalyType] = None,
        seed: Optional[int] = None,
    ) -> Tuple[List[VitalSign], PatientMeta, dict]:
        """生成单个病例的时序数据

        Args:
            duration_minutes: 持续时间（分钟）
            interval_seconds: 采样间隔（秒）
            inject_anomaly: 是否注入异常
            anomaly_type: 异常类型（None则随机）
            seed: 随机种子

        Returns:
            (时序数据列表, 病人元信息, 生成参数)
        """
        if seed is not None:
            case_rng = np.random.default_rng(seed)
        else:
            case_rng = self.rng

        n_points = (duration_minutes * 60) // interval_seconds

        # 生成基线数据
        hr, sbp, dbp, spo2, temp, timestamps = self._generate_normal_baseline(
            n_points, interval_seconds
        )

        # 构建 VitalSign 列表
        vital_signs = []
        for i in range(n_points):
            vs = VitalSign(
                timestamp=timestamps[i],
                heart_rate=round(hr[i], 1),
                blood_pressure_systolic=round(sbp[i], 1),
                blood_pressure_diastolic=round(dbp[i], 1),
                oxygen_saturation=round(spo2[i], 1),
                temperature=round(temp[i], 2),
            )
            vital_signs.append(vs)

        extra_info = {"anomaly_injected": False}

        # 注入异常
        if inject_anomaly:
            if anomaly_type is None:
                anomaly_type = case_rng.choice(
                    [
                        AnomalyType.SLOPE_CHANGE,
                        AnomalyType.OSCILLATION,
                        AnomalyType.SUDDEN_DROP,
                        AnomalyType.DRIFT,
                    ]
                )
            vital_signs, extra_info = self.inject_anomaly(vital_signs, anomaly_type)
            extra_info["anomaly_injected"] = True
            extra_info["anomaly_type"] = anomaly_type.value

        # 病人元信息
        meta = PatientMeta(
            patient_id=f"P{case_rng.integers(10000, 99999):05d}",
            surgery_type=case_rng.choice(
                ["腹腔镜胆囊切除术", "结肠癌根治术", "乳腺癌改良根治术", "全膝关节置换术", "开腹胃癌根治术"]
            ),
            anesthesia_method=case_rng.choice(["全麻", "硬膜外", "腰麻", "局麻+镇静"]),
            bmi=round(case_rng.uniform(18, 32), 1),
            comorbidities=[
                c
                for c in [
                    "高血压",
                    "糖尿病",
                    "冠心病",
                    "慢阻肺",
                    "脑梗史",
                ]
                if case_rng.choice([True, False])
            ],
        )

        return vital_signs, meta, extra_info


def generate_batch(
    n_cases: int,
    output_dir: str,
    seed: int = 42,
    duration_minutes: int = 120,
) -> List[str]:
    """批量生成多个病例数据

    Args:
        n_cases: 病例数
        output_dir: 输出目录
        seed: 随机种子
        duration_minutes: 每病例持续时间

    Returns:
        生成的CSV文件路径列表
    """
    import os
    from .models import VitalType

    rng = np.random.default_rng(seed)
    generator = MonitorDataGenerator(seed=seed)

    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_files = []

    for i in range(n_cases):
        # 每个病例独立种子
        case_seed = rng.integers(0, 2**31)
        case_seed_generator = MonitorDataGenerator(seed=case_seed)

        # 30%概率注入异常
        inject_anomaly = rng.random() < 0.3
        if inject_anomaly:
            anomaly_type = rng.choice(
                [
                    AnomalyType.SLOPE_CHANGE,
                    AnomalyType.OSCILLATION,
                    AnomalyType.SUDDEN_DROP,
                    AnomalyType.DRIFT,
                ]
            )
        else:
            anomaly_type = None

        vital_signs, meta, extra = case_seed_generator.generate_case(
            duration_minutes=duration_minutes,
            interval_seconds=60,
            inject_anomaly=inject_anomaly,
            anomaly_type=anomaly_type,
        )

        # 生成CSV
        import csv

        csv_filename = f"vital_signals_{timestamp_str}_case{i+1:03d}.csv"
        csv_path = os.path.join(output_dir, csv_filename)

        os.makedirs(output_dir, exist_ok=True)

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "timestamp",
                    "heart_rate",
                    "blood_pressure_systolic",
                    "blood_pressure_diastolic",
                    "oxygen_saturation",
                    "temperature",
                    "patient_id",
                    "surgery_type",
                    "anesthesia_method",
                    "bmi",
                    "comorbidities",
                    "anomaly_injected",
                    "anomaly_type",
                ]
            )
            for vs in vital_signs:
                writer.writerow(
                    [
                        vs.timestamp.isoformat(),
                        vs.heart_rate,
                        vs.blood_pressure_systolic,
                        vs.blood_pressure_diastolic,
                        vs.oxygen_saturation,
                        vs.temperature,
                        meta.patient_id,
                        meta.surgery_type,
                        meta.anesthesia_method,
                        meta.bmi,
                        "|".join(meta.comorbidities),
                        extra.get("anomaly_injected", False),
                        extra.get("anomaly_type", ""),
                    ]
                )

        output_files.append(csv_path)

    return output_files
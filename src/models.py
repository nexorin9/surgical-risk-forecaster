"""核心数据模型 - Core Data Models"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import List, Optional


class VitalType(Enum):
    """生命体征类型"""
    HEART_RATE = "heart_rate"
    BLOOD_PRESSURE_SYSTOLIC = "blood_pressure_systolic"
    BLOOD_PRESSURE_DIASTOLIC = "blood_pressure_diastolic"
    OXYGEN_SATURATION = "oxygen_saturation"
    TEMPERATURE = "temperature"


class AnomalyType(Enum):
    """异常类型"""
    NORMAL = "normal"
    SLOPE_CHANGE = "slope_change"          # 先快后慢型
    OSCILLATION = "oscillation"              # 振荡型
    SUDDEN_DROP = "sudden_drop"              # 骤降型
    DRIFT = "drift"                          # 漂移型
    COMBINED = "combined"                    # 组合异常


class RiskLevel(Enum):
    """风险等级"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class VitalSign:
    """单条生命体征数据"""
    timestamp: datetime
    heart_rate: float                    # 心率 (bpm)
    blood_pressure_systolic: float        # 收缩压 (mmHg)
    blood_pressure_diastolic: float       # 舒张压 (mmHg)
    oxygen_saturation: float              # 血氧饱和度 (%)
    temperature: float                    # 体温 (°C)

    def get_value(self, vital_type: VitalType) -> float:
        """获取指定类型的体征值"""
        mapping = {
            VitalType.HEART_RATE: self.heart_rate,
            VitalType.BLOOD_PRESSURE_SYSTOLIC: self.blood_pressure_systolic,
            VitalType.BLOOD_PRESSURE_DIASTOLIC: self.blood_pressure_diastolic,
            VitalType.OXYGEN_SATURATION: self.oxygen_saturation,
            VitalType.TEMPERATURE: self.temperature,
        }
        return mapping.get(vital_type, 0.0)


@dataclass
class TemporalWindow:
    """时间窗口数据"""
    start_time: datetime
    end_time: datetime
    values: List[float]                   # 时序值序列
    vital_type: VitalType                 # 体征类型

    @property
    def duration_minutes(self) -> float:
        """窗口持续时间（分钟）"""
        delta = self.end_time - self.start_time
        return delta.total_seconds() / 60.0

    @property
    def mean(self) -> float:
        """均值"""
        return sum(self.values) / len(self.values) if self.values else 0.0

    @property
    def std(self) -> float:
        """标准差"""
        if len(self.values) < 2:
            return 0.0
        mean = self.mean
        variance = sum((x - mean) ** 2 for x in self.values) / (len(self.values) - 1)
        return variance ** 0.5


@dataclass
class EWMAStats:
    """EWMA统计量"""
    timestamp: datetime
    value: float                          # EWMA统计量值
    ucl: float                            # 上限控制限
    lcl: float                            # 下限控制限
    is_breach: bool                       # 是否超出控制限
    vital_type: VitalType                 # 体征类型


@dataclass
class AnomalyEvent:
    """异常事件"""
    start_time: datetime
    end_time: Optional[datetime]
    anomaly_type: AnomalyType
    vital_type: VitalType
    severity_score: float                 # 严重程度评分 (0-10)
    description: str                      # 异常描述
    details: dict = field(default_factory=dict)  # 附加详情

    def to_dict(self) -> dict:
        """转换为字典格式"""
        return {
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "anomaly_type": self.anomaly_type.value,
            "vital_type": self.vital_type.value,
            "severity_score": self.severity_score,
            "description": self.description,
            "details": self.details,
        }


@dataclass
class PatientMeta:
    """病人元信息"""
    patient_id: str                       # 住院号
    surgery_type: str                     # 手术类型
    anesthesia_method: str                # 麻醉方式
    bmi: float                            # 体重指数
    comorbidities: List[str] = field(default_factory=list)  # 基础疾病标签


@dataclass
class RiskAssessment:
    """风险评估结果"""
    timestamp: datetime
    overall_score: float                  # 综合风险评分 (0-100)
    risk_level: RiskLevel
    component_scores: dict                 # 各指标评分
    anomaly_events: List[AnomalyEvent]     # 异常事件列表

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp.isoformat(),
            "overall_score": self.overall_score,
            "risk_level": self.risk_level.value,
            "component_scores": self.component_scores,
            "anomaly_events": [e.to_dict() for e in self.anomaly_events],
        }

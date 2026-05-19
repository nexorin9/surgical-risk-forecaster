"""风险评分聚合器 - Risk Score Aggregator

对心率/血压/血氧/体温各指标的EWMA异常+形态异常评分，
用加权求和得到综合风险评分(0-100)。支持配置各指标权重。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .models import VitalType, RiskLevel, AnomalyEvent


@dataclass
class RiskScoreConfig:
    """风险评分配置"""
    # 各指标权重（和为1）
    weights: Dict[VitalType, float] = field(default_factory=lambda: {
        VitalType.HEART_RATE: 0.30,
        VitalType.BLOOD_PRESSURE_SYSTOLIC: 0.25,
        VitalType.BLOOD_PRESSURE_DIASTOLIC: 0.15,
        VitalType.OXYGEN_SATURATION: 0.20,
        VitalType.TEMPERATURE: 0.10,
    })
    # EWMA breach 权重
    ewma_weight: float = 0.5
    # 形态异常权重
    morphology_weight: float = 0.5


class RiskScorer:
    """风险评分聚合器"""

    def __init__(self, config: Optional[RiskScoreConfig] = None):
        self.config = config or RiskScoreConfig()

    def aggregate_score(
        self,
        ewma_scores: Dict[VitalType, float],
        morphology_scores: Dict[VitalType, float],
    ) -> float:
        """聚合多指标评分得到综合风险评分

        Args:
            ewma_scores: 各指标EWMA异常评分 (0-10)
            morphology_scores: 各指标形态异常评分 (0-10)

        Returns:
            float: 综合风险评分 (0-100)
        """
        total_score = 0.0
        total_weight = 0.0

        for vital_type, weight in self.config.weights.items():
            ewma = ewma_scores.get(vital_type, 0.0)
            morph = morphology_scores.get(vital_type, 0.0)

            # 组合异常评分
            combined = (
                self.config.ewma_weight * ewma +
                self.config.morphology_weight * morph
            )

            total_score += combined * weight * 10  # 转换为0-100
            total_weight += weight

        if total_weight > 0:
            return min(100.0, max(0.0, total_score / total_weight))
        return 0.0

    def get_risk_level(self, score: float) -> RiskLevel:
        """将评分映射为风险等级

        Args:
            score: 综合风险评分 (0-100)

        Returns:
            RiskLevel: 风险等级
        """
        if score < 20:
            return RiskLevel.LOW
        elif score < 50:
            return RiskLevel.MEDIUM
        elif score < 75:
            return RiskLevel.HIGH
        else:
            return RiskLevel.CRITICAL

    def compute_ewma_score(
        self,
        num_breaches: int,
        max_deviation: float,
    ) -> float:
        """根据EWMA违规情况计算评分

        Args:
            num_breaches: 违规次数
            max_deviation: 最大偏离程度

        Returns:
            float: EWMA评分 (0-10)
        """
        if num_breaches == 0:
            return 0.0

        # 评分 = min(10, 违规次数 * 1.5 + 最大偏离 * 0.5)，两项均有上限
        base_score = min(7.0, num_breaches * 1.5)  # 违规次数最多贡献7分
        deviation_score = min(3.0, max_deviation * 0.5)  # 偏离程度最多贡献3分
        return min(10.0, base_score + deviation_score)

    def compute_morphology_score(
        self,
        anomaly_events: List[AnomalyEvent],
    ) -> float:
        """根据形态异常事件计算评分

        Args:
            anomaly_events: 形态异常事件列表

        Returns:
            float: 形态异常评分 (0-10)
        """
        if not anomaly_events:
            return 0.0

        # 最高严重程度的异常决定评分
        max_severity = max(e.severity_score for e in anomaly_events)

        # 异常数量加权
        count_factor = min(2.0, 1.0 + len(anomaly_events) * 0.1)

        return min(10.0, max_severity * count_factor)

    def score_per_vital(
        self,
        vital_type: VitalType,
        num_ewma_breaches: int,
        max_ewma_deviation: float,
        morphology_events: List[AnomalyEvent],
    ) -> float:
        """计算单个体征类型的综合评分

        Args:
            vital_type: 体征类型
            num_ewma_breaches: EWMA违规次数
            max_ewma_deviation: 最大EWMA偏离
            morphology_events: 形态异常事件列表

        Returns:
            float: 综合评分 (0-10)
        """
        ewma_score = self.compute_ewma_score(num_ewma_breaches, max_ewma_deviation)
        morph_score = self.compute_morphology_score(morphology_events)

        combined = (
            self.config.ewma_weight * ewma_score +
            self.config.morphology_weight * morph_score
        )

        return min(10.0, combined)
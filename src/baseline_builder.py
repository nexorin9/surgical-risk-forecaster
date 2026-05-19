"""个体化基线建立器 - Individualized Baseline Builder"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.ewma_engine import EWMAConfig, EWMAEngine, ControlLimitType
from src.models import VitalSign, VitalType


@dataclass
class BaselineLimits:
    """个体化控制限"""
    ucl: float  # 上控制限
    lcl: float  # 下控制限
    center_line: float  # 中心线
    baseline_std: float  # 基线标准差
    is_personalized: bool  # 是否为个体化基线
    source: str  # 数据来源描述


@dataclass
class PopulationBaseline:
    """群体基线（默认参考值）

    Tuple格式: (center, lcl, ucl) - 中心线、下控制限、上控制限
    """
    heart_rate: Tuple[float, float, float] = (75, 60, 100)  # (center, lcl, ucl)
    blood_pressure_systolic: Tuple[float, float, float] = (120, 90, 150)
    blood_pressure_diastolic: Tuple[float, float, float] = (80, 60, 100)
    oxygen_saturation: Tuple[float, float, float] = (98, 95, 100)
    temperature: Tuple[float, float, float] = (36.5, 36.0, 37.5)


class BaselineBuilder:
    """个体化基线建立器

    从术前窗口数据建立个体化基线，用于术中实时监控的个体化控制限。
    当术前数据不足时，回退到群体基线。
    """

    # 最小术前窗口大小（数据点数量）
    MIN_WINDOW_SIZE = 5
    # 推荐术前窗口大小
    RECOMMENDED_WINDOW_SIZE = 30

    def __init__(self, population_baseline: Optional[PopulationBaseline] = None):
        """初始化基线建立器

        Args:
            population_baseline: 群体基线（可选，用于回退）
        """
        self.population_baseline = population_baseline or PopulationBaseline()

    def build_baseline(
        self,
        preop_signals: List[VitalSign],
        vital_type: VitalType,
        ewma_config: Optional[EWMAConfig] = None,
    ) -> BaselineLimits:
        """从术前数据建立个体化基线

        Args:
            preop_signals: 术前生命体征数据列表
            vital_type: 体征类型
            ewma_config: EWMA配置（可选）

        Returns:
            BaselineLimits: 控制限
        """
        ewma_config = ewma_config or EWMAConfig()
        n = len(preop_signals)

        # 数据不足时回退到群体基线
        if n < self.MIN_WINDOW_SIZE:
            return self._get_population_baseline(vital_type)

        # 提取指定类型的体征值
        values = np.array([s.get_value(vital_type) for s in preop_signals])
        timestamps = [s.timestamp.isoformat() for s in preop_signals]

        # 计算统计量
        mean = np.mean(values)
        std = np.std(values)

        # 计算EWMA（用于平滑控制限）
        engine = EWMAEngine(ewma_config)
        ewma_result = engine.compute_ewma(values, timestamps)

        # 基于个体数据计算控制限
        if ewma_config.limit_type == ControlLimitType.SIGMA:
            k = ewma_config.sigma_multiplier
            ucl = mean + k * std
            lcl = mean - k * std
        else:
            ucl = np.percentile(values, 97.5)
            lcl = np.percentile(values, 2.5)

        # 判断是否为推荐窗口大小
        is_full_baseline = n >= self.RECOMMENDED_WINDOW_SIZE

        return BaselineLimits(
            ucl=ucl,
            lcl=lcl,
            center_line=mean,
            baseline_std=std,
            is_personalized=True,
            source=f"个体化基线 (n={n}, {'充足' if is_full_baseline else '不足30点'})",
        )

    def _get_population_baseline(self, vital_type: VitalType) -> BaselineLimits:
        """获取群体基线（回退方案）

        Args:
            vital_type: 体征类型

        Returns:
            BaselineLimits: 群体基线控制限
        """
        mapping = {
            VitalType.HEART_RATE: self.population_baseline.heart_rate,
            VitalType.BLOOD_PRESSURE_SYSTOLIC: self.population_baseline.blood_pressure_systolic,
            VitalType.BLOOD_PRESSURE_DIASTOLIC: self.population_baseline.blood_pressure_diastolic,
            VitalType.OXYGEN_SATURATION: self.population_baseline.oxygen_saturation,
            VitalType.TEMPERATURE: self.population_baseline.temperature,
        }

        center, lcl, ucl = mapping.get(vital_type, (0, 0, 0))
        std = (ucl - center) / 3  # 估算标准差

        return BaselineLimits(
            ucl=ucl,
            lcl=lcl,
            center_line=center,
            baseline_std=std,
            is_personalized=False,
            source="群体基线 (术前数据不足)",
        )

    def get_personalized_limits(
        self,
        preop_signals: List[VitalSign],
        ewma_config: Optional[EWMAConfig] = None,
    ) -> Dict[VitalType, BaselineLimits]:
        """获取所有体征类型的个体化控制限

        Args:
            preop_signals: 术前生命体征数据列表
            ewma_config: EWMA配置（可选）

        Returns:
            Dict[VitalType, BaselineLimits]: 各体征类型的控制限
        """
        limits = {}
        for vital_type in VitalType:
            limits[vital_type] = self.build_baseline(
                preop_signals, vital_type, ewma_config
            )
        return limits

    def is_baseline_sufficient(self, preop_signals: List[VitalSign]) -> bool:
        """检查术前数据是否充足

        Args:
            preop_signals: 术前生命体征数据列表

        Returns:
            bool: 是否充足
        """
        return len(preop_signals) >= self.RECOMMENDED_WINDOW_SIZE


def compute_personalized_ewma_config(
    preop_signals: List[VitalSign],
    default_config: Optional[EWMAConfig] = None,
) -> EWMAConfig:
    """根据术前数据自动调整EWMA配置

    当术前数据充足时，使用较保守的衰减参数（更重视历史数据）；
    数据不足时，使用较激进的参数（更重视当前值）。

    Args:
        preop_signals: 术前生命体征数据列表
        default_config: 默认EWMA配置

    Returns:
        EWMAConfig: 调整后的EWMA配置
    """
    default_config = default_config or EWMAConfig()
    n = len(preop_signals)

    if n >= BaselineBuilder.RECOMMENDED_WINDOW_SIZE:
        # 数据充足：使用保守配置
        return EWMAConfig(
            lambda_decay=0.2,  # 更重视历史
            sigma_multiplier=default_config.sigma_multiplier,
            limit_type=default_config.limit_type,
        )
    elif n >= BaselineBuilder.MIN_WINDOW_SIZE:
        # 数据一般：使用默认配置
        return default_config
    else:
        # 数据不足：使用激进配置
        return EWMAConfig(
            lambda_decay=0.4,  # 更重视当前
            sigma_multiplier=2.5,  # 稍微收紧控制限
            limit_type=default_config.limit_type,
        )
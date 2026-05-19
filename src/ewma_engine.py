"""EWMA 控制图分析引擎"""

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np


class ControlLimitType(Enum):
    """控制限类型"""
    SIGMA = "sigma"  # 基于标准差的控制限
    PERCENTILE = "percentile"  # 基于百分位的控制限


@dataclass
class EWMAConfig:
    """EWMA 配置"""
    lambda_decay: float = 0.3  # EWMA 衰减参数 (0 < lambda <= 1)
    sigma_multiplier: float = 3.0  # 控制限倍数 (通常用3-sigma)
    limit_type: ControlLimitType = ControlLimitType.SIGMA
    # 滑动窗口大小，None表示使用全部历史
    window_size: Optional[int] = None


@dataclass
class EWMAResult:
    """EWMA 计算结果"""
    ewma_values: np.ndarray  # EWMA 统计量序列
    ucl: float  # 上控制限
    lcl: float  # 下控制限
    center_line: float  # 中心线（均值）
    timestamps: List[str]  # 对应时间戳


@dataclass
class BreachEvent:
    """违规事件"""
    timestamp: str
    value: float
    ewma_value: float
    is_upper: bool  # True=超出UCL, False=超出LCL
    deviation: float  # 偏离控制限的程度


class EWMAEngine:
    """EWMA 控制图分析引擎"""

    def __init__(self, config: Optional[EWMAConfig] = None):
        self.config = config or EWMAConfig()

    def compute_ewma(
        self,
        values: np.ndarray,
        timestamps: Optional[List[str]] = None,
    ) -> EWMAResult:
        """计算 EWMA 统计量和控制限

        Args:
            values: 输入值序列
            timestamps: 对应时间戳

        Returns:
            EWMAResult: 包含EWMA序列和控制限
        """
        n = len(values)
        if timestamps is None:
            timestamps = [f"t{i}" for i in range(n)]
        elif len(timestamps) != n:
            raise ValueError("timestamps length must match values length")

        # 计算均值和标准差
        mean = np.mean(values)
        std = np.std(values)

        # 根据配置计算控制限
        if self.config.limit_type == ControlLimitType.SIGMA:
            k = self.config.sigma_multiplier
            ucl = mean + k * std
            lcl = mean - k * std
        else:
            # 百分位方式
            ucl = np.percentile(values, 97.5)
            lcl = np.percentile(values, 2.5)

        # 计算 EWMA 序列
        lambda_decay = self.config.lambda_decay
        ewma = np.zeros(n)
        ewma[0] = mean  # 初始值设为均值

        for i in range(1, n):
            ewma[i] = lambda_decay * values[i] + (1 - lambda_decay) * ewma[i - 1]

        return EWMAResult(
            ewma_values=ewma,
            ucl=ucl,
            lcl=lcl,
            center_line=mean,
            timestamps=timestamps,
        )

    def detect_breaches(self, result: EWMAResult) -> List[BreachEvent]:
        """检测 EWMA 点超出控制限

        Args:
            result: EWMA 计算结果

        Returns:
            List[BreachEvent]: 违规事件列表
        """
        breaches = []
        for i, ewma_val in enumerate(result.ewma_values):
            if ewma_val > result.ucl:
                breaches.append(BreachEvent(
                    timestamp=result.timestamps[i],
                    value=0,  # 原始值未传入
                    ewma_value=ewma_val,
                    is_upper=True,
                    deviation=ewma_val - result.ucl,
                ))
            elif ewma_val < result.lcl:
                breaches.append(BreachEvent(
                    timestamp=result.timestamps[i],
                    value=0,
                    ewma_value=ewma_val,
                    is_upper=False,
                    deviation=result.lcl - ewma_val,
                ))
        return breaches

    def compute_rolling_ewma(
        self,
        values: np.ndarray,
        window_size: int,
    ) -> Tuple[np.ndarray, float, float]:
        """滑动窗口EWMA计算（用于实时监控）

        Args:
            values: 输入值序列
            window_size: 滑动窗口大小

        Returns:
            (ewma序列, 最终UCL, 最终LCL)
        """
        if len(values) < window_size:
            window_size = len(values)

        # 用初始窗口建立基线
        baseline_values = values[:window_size]
        baseline_result = self.compute_ewma(baseline_values)

        ewma_values = np.zeros(len(values))
        ewma_values[:window_size] = baseline_result.ewma_values

        ucl = baseline_result.ucl
        lcl = baseline_result.lcl

        # 滑动更新
        lambda_decay = self.config.lambda_decay
        for i in range(window_size, len(values)):
            ewma_values[i] = (
                lambda_decay * values[i] + (1 - lambda_decay) * ewma_values[i - 1]
            )

        return ewma_values, ucl, lcl


def compute_ewma(
    values: np.ndarray,
    lambda_decay: float = 0.3,
    sigma_multiplier: float = 3.0,
) -> Tuple[np.ndarray, float, float, float]:
    """便捷函数：计算EWMA统计量

    Args:
        values: 输入值序列
        lambda_decay: EWMA衰减参数
        sigma_multiplier: 控制限倍数

    Returns:
        (ewma序列, ucl, lcl, center_line)
    """
    engine = EWMAEngine(EWMAConfig(
        lambda_decay=lambda_decay,
        sigma_multiplier=sigma_multiplier,
    ))
    result = engine.compute_ewma(values)
    return result.ewma_values, result.ucl, result.lcl, result.center_line
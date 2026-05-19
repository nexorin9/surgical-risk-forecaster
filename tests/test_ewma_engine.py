"""测试EWMA控制图引擎"""

import pytest
import numpy as np
from src.ewma_engine import (
    EWMAEngine,
    EWMAConfig,
    EWMAResult,
    compute_ewma,
    ControlLimitType,
)


class TestEWMAConfig:
    """测试EWMA配置"""

    def test_default_config(self):
        """测试默认配置"""
        config = EWMAConfig()
        assert config.lambda_decay == 0.3
        assert config.sigma_multiplier == 3.0
        assert config.limit_type == ControlLimitType.SIGMA

    def test_custom_config(self):
        """测试自定义配置"""
        config = EWMAConfig(
            lambda_decay=0.5,
            sigma_multiplier=2.5,
            limit_type=ControlLimitType.PERCENTILE,
        )
        assert config.lambda_decay == 0.5
        assert config.sigma_multiplier == 2.5


class TestEWMAEngine:
    """测试EWMA引擎"""

    def test_compute_ewma_basic(self):
        """测试EWMA基本计算"""
        engine = EWMAEngine()
        values = np.array([80, 82, 85, 83, 86, 84, 87, 85, 88, 86])
        result = engine.compute_ewma(values)

        assert isinstance(result, EWMAResult)
        assert len(result.ewma_values) == 10
        assert result.ucl > result.center_line
        assert result.lcl < result.center_line

    def test_compute_ewma_with_timestamps(self):
        """测试带时间戳的EWMA计算"""
        engine = EWMAEngine()
        values = np.random.normal(80, 5, 20)
        timestamps = [f"2026-01-01T{i:02d}:00:00" for i in range(20)]

        result = engine.compute_ewma(values, timestamps)

        assert len(result.timestamps) == 20
        assert result.timestamps[0] == "2026-01-01T00:00:00"

    def test_ewma_values_converge(self):
        """测试EWMA值逐渐收敛"""
        engine = EWMAEngine(EWMAConfig(lambda_decay=0.3))
        # 初始值远离均值
        values = np.array([50, 100, 75, 80, 82, 85, 83, 81])
        result = engine.compute_ewma(values)

        # 后续值应更接近EWMA初始均值
        assert result.ewma_values[-1] != values[-1]

    def test_detect_breaches_upper(self):
        """测试超出UCL检测 - 使用已知稳定数据建立控制限"""
        engine = EWMAEngine(EWMAConfig(lambda_decay=0.3, sigma_multiplier=2.0))
        # 第一阶段：建立稳定基线
        baseline_values = np.array([80, 81, 82, 80, 79, 81, 82, 80, 81, 79] * 5)  # 50个稳定值
        baseline_result = engine.compute_ewma(baseline_values)
        ucl, lcl = baseline_result.ucl, baseline_result.lcl
        print(f"Baseline UCL={ucl:.2f}, LCL={lcl:.2f}")

        # 第二阶段：注入会让EWMA超出UCL的极端值
        # 已知EWMA公式: S_t = lambda*X_t + (1-lambda)*S_{t-1}
        # 要让S_t > UCL, 需要 X_t > (UCL - (1-lambda)*S_{t-1}) / lambda
        # 当S_{t-1}≈80时，需要 X_t > (145 - 0.7*80) / 0.3 ≈ 217
        extreme_values = np.concatenate([baseline_values, [250]])
        result = engine.compute_ewma(extreme_values)
        breaches = engine.detect_breaches(result)
        # 最后几个EWMA值应该超出基于基线数据的控制限
        print(f"Last 3 EWMA values: {result.ewma_values[-3:]}")
        assert len(breaches) >= 1, f"Expected breach but got none. UCL={ucl}, last EWMA={result.ewma_values[-1]}"

    def test_detect_breaches_lower(self):
        """测试超出LCL检测 - 使用已知稳定数据建立控制限"""
        engine = EWMAEngine(EWMAConfig(lambda_decay=0.3, sigma_multiplier=2.0))
        baseline_values = np.array([80, 81, 82, 80, 79, 81, 82, 80, 81, 79] * 5)
        baseline_result = engine.compute_ewma(baseline_values)
        ucl, lcl = baseline_result.ucl, baseline_result.lcl
        print(f"Baseline UCL={ucl:.2f}, LCL={lcl:.2f}")

        # 注入极端低值，要让EWMA < LCL
        # 当S_{t-1}≈80时，需要 X_t < (LCL - 0.7*80) / 0.3
        extreme_values = np.concatenate([baseline_values, [5]])
        result = engine.compute_ewma(extreme_values)
        breaches = engine.detect_breaches(result)
        print(f"Last 3 EWMA values: {result.ewma_values[-3:]}")
        assert len(breaches) >= 1, f"Expected breach but got none. LCL={lcl}, last EWMA={result.ewma_values[-1]}"

    def test_compute_rolling_ewma(self):
        """测试滑动窗口EWMA"""
        engine = EWMAEngine(EWMAConfig(lambda_decay=0.3))
        values = np.random.normal(80, 5, 100)
        ewma_values, ucl, lcl = engine.compute_rolling_ewma(values, window_size=30)

        assert len(ewma_values) == 100
        assert ucl > lcl

    def test_short_window(self):
        """测试窗口小于数据长度的情况"""
        engine = EWMAEngine()
        values = np.array([80, 85, 90])
        ewma_values, ucl, lcl = engine.compute_rolling_ewma(values, window_size=10)

        assert len(ewma_values) == 3


class TestConvenienceFunction:
    """测试便捷函数"""

    def test_compute_ewma_function(self):
        """测试便捷函数"""
        values = np.array([80, 82, 85, 83, 86, 84, 87, 85, 88, 86])
        ewma, ucl, lcl, center = compute_ewma(values, lambda_decay=0.3)

        assert len(ewma) == 10
        assert ucl > center
        assert lcl < center

    def test_compute_ewma_with_custom_params(self):
        """测试自定义参数"""
        values = np.random.normal(80, 5, 50)
        ewma, ucl, lcl, center = compute_ewma(values, lambda_decay=0.5, sigma_multiplier=2.5)

        assert len(ewma) == 50
        assert ucl > center > lcl


class TestEWMAResult:
    """测试EWMA结果结构"""

    def test_result_structure(self):
        """测试结果结构"""
        engine = EWMAEngine()
        values = np.array([80, 82, 85, 83])
        result = engine.compute_ewma(values)

        assert hasattr(result, 'ewma_values')
        assert hasattr(result, 'ucl')
        assert hasattr(result, 'lcl')
        assert hasattr(result, 'center_line')
        assert hasattr(result, 'timestamps')

        assert isinstance(result.ewma_values, np.ndarray)
        assert isinstance(result.ucl, float)
        assert isinstance(result.lcl, float)
        assert isinstance(result.center_line, float)
        assert isinstance(result.timestamps, list)
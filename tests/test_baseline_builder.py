"""测试个体化基线建立器"""

from datetime import datetime, timedelta

import pytest

from src.baseline_builder import (
    BaselineBuilder,
    BaselineLimits,
    PopulationBaseline,
    compute_personalized_ewma_config,
)
from src.ewma_engine import EWMAConfig, ControlLimitType
from src.models import VitalSign, VitalType


def make_vital_sign(
    timestamp: datetime,
    heart_rate: float = 75.0,
    bp_sys: float = 120.0,
    bp_dia: float = 80.0,
    spo2: float = 98.0,
    temp: float = 36.5,
) -> VitalSign:
    """创建测试用VitalSign对象"""
    return VitalSign(
        timestamp=timestamp,
        heart_rate=heart_rate,
        blood_pressure_systolic=bp_sys,
        blood_pressure_diastolic=bp_dia,
        oxygen_saturation=spo2,
        temperature=temp,
    )


def test_population_baseline_heart_rate():
    """测试群体基线心率值"""
    baseline = PopulationBaseline()
    assert baseline.heart_rate == (75, 60, 100)


def test_baseline_builder_init():
    """测试基线建立器初始化"""
    builder = BaselineBuilder()
    assert builder.population_baseline is not None


def test_baseline_sufficient_true():
    """测试充足数据判断 - 充足"""
    builder = BaselineBuilder()
    signals = [make_vital_sign(datetime.now()) for _ in range(30)]
    assert builder.is_baseline_sufficient(signals) is True


def test_baseline_sufficient_false():
    """测试充足数据判断 - 不足"""
    builder = BaselineBuilder()
    signals = [make_vital_sign(datetime.now()) for _ in range(5)]
    assert builder.is_baseline_sufficient(signals) is False


def test_build_baseline_with_insufficient_data():
    """测试数据不足时回退到群体基线"""
    builder = BaselineBuilder()
    # 只有3个数据点，不足MIN_WINDOW_SIZE=5
    signals = [
        make_vital_sign(datetime.now() + timedelta(minutes=i))
        for i in range(3)
    ]

    limits = builder.build_baseline(signals, VitalType.HEART_RATE)

    assert limits.is_personalized is False
    assert limits.source == "群体基线 (术前数据不足)"
    # 群体基线心率center=75, ucl=100, lcl=60
    assert limits.center_line == 75
    assert limits.ucl == 100
    assert limits.lcl == 60


def test_build_baseline_with_sufficient_data():
    """测试充足数据时建立个体化基线"""
    builder = BaselineBuilder()
    # 生成30个数据点（推荐窗口大小）
    base_time = datetime.now()
    signals = [
        make_vital_sign(
            base_time + timedelta(minutes=i),
            heart_rate=75.0 + (i % 5),  # 有一些变化
        )
        for i in range(30)
    ]

    limits = builder.build_baseline(signals, VitalType.HEART_RATE)

    assert limits.is_personalized is True
    assert "个体化基线" in limits.source
    # 均值应该接近75
    assert 70 < limits.center_line < 80


def test_build_baseline_with_minimal_data():
    """测试最小窗口数据（刚好5点）"""
    builder = BaselineBuilder()
    base_time = datetime.now()
    signals = [
        make_vital_sign(
            base_time + timedelta(minutes=i),
            heart_rate=80.0,
        )
        for i in range(5)
    ]

    limits = builder.build_baseline(signals, VitalType.HEART_RATE)

    # 5点刚好满足MIN_WINDOW_SIZE，应该建立个体化基线
    assert limits.is_personalized is True


def test_get_personalized_limits_all_vitals():
    """测试获取所有体征类型的控制限"""
    builder = BaselineBuilder()
    base_time = datetime.now()
    signals = [
        make_vital_sign(
            base_time + timedelta(minutes=i),
            heart_rate=70 + i % 3,
            bp_sys=120 + i % 5,
            bp_dia=80 + i % 3,
            spo2=98 - i % 2,
            temp=36.5 + (i % 3) * 0.1,  # 有变化的血温
        )
        for i in range(30)
    ]

    limits = builder.get_personalized_limits(signals)

    assert len(limits) == len(VitalType)
    for vital_type in VitalType:
        assert vital_type in limits
        assert isinstance(limits[vital_type], BaselineLimits)
        assert limits[vital_type].ucl > limits[vital_type].lcl


def test_build_baseline_blood_pressure():
    """测试血压个体化基线"""
    builder = BaselineBuilder()
    base_time = datetime.now()
    signals = [
        make_vital_sign(
            base_time + timedelta(minutes=i),
            bp_sys=130 + i % 4,
            bp_dia=85 + i % 3,
        )
        for i in range(30)
    ]

    sys_limits = builder.build_baseline(signals, VitalType.BLOOD_PRESSURE_SYSTOLIC)
    dia_limits = builder.build_baseline(signals, VitalType.BLOOD_PRESSURE_DIASTOLIC)

    # 收缩压均值应接近130
    assert 125 < sys_limits.center_line < 135
    # 舒张压均值应接近85
    assert 80 < dia_limits.center_line < 90


def test_build_baseline_oxygen_saturation():
    """测试血氧饱和度个体化基线"""
    builder = BaselineBuilder()
    base_time = datetime.now()
    signals = [
        make_vital_sign(
            base_time + timedelta(minutes=i),
            spo2=97.0 + (i % 2),  # 97-98之间
        )
        for i in range(30)
    ]

    limits = builder.build_baseline(signals, VitalType.OXYGEN_SATURATION)

    assert limits.is_personalized is True
    assert 96 < limits.center_line < 99


def test_compute_personalized_ewma_config_sufficient():
    """测试充足数据时的EWMA配置调整"""
    base_time = datetime.now()
    signals = [make_vital_sign(base_time + timedelta(minutes=i)) for i in range(30)]

    config = compute_personalized_ewma_config(signals)

    # 充足数据应该使用较保守的lambda
    assert config.lambda_decay == 0.2


def test_compute_personalized_ewma_config_insufficient():
    """测试数据不足时的EWMA配置调整"""
    base_time = datetime.now()
    signals = [make_vital_sign(base_time + timedelta(minutes=i)) for i in range(3)]

    config = compute_personalized_ewma_config(signals)

    # 不足数据应该使用较激进的lambda和更紧的控制限
    assert config.lambda_decay == 0.4
    assert config.sigma_multiplier == 2.5


def test_compute_personalized_ewma_config_default():
    """测试默认EWMA配置"""
    base_time = datetime.now()
    signals = [make_vital_sign(base_time + timedelta(minutes=i)) for i in range(10)]

    default_cfg = EWMAConfig(lambda_decay=0.3, sigma_multiplier=3.0)
    config = compute_personalized_ewma_config(signals, default_cfg)

    # 中等数据量使用默认配置
    assert config.lambda_decay == 0.3


def test_baseline_limits_dataclass():
    """测试BaselineLimits数据类"""
    limits = BaselineLimits(
        ucl=100,
        lcl=60,
        center_line=80,
        baseline_std=10,
        is_personalized=True,
        source="测试",
    )

    assert limits.ucl == 100
    assert limits.lcl == 60
    assert limits.center_line == 80
    assert limits.baseline_std == 10
    assert limits.is_personalized is True
    assert limits.source == "测试"


def test_custom_population_baseline():
    """测试自定义群体基线"""
    custom = PopulationBaseline(
        heart_rate=(80, 65, 105),  # (center, lcl, ucl)
    )

    builder = BaselineBuilder(custom)
    base_time = datetime.now()
    # 只有2个点，远不足MIN_WINDOW_SIZE
    signals = [
        make_vital_sign(base_time + timedelta(minutes=i), heart_rate=80)
        for i in range(2)
    ]

    limits = builder.build_baseline(signals, VitalType.HEART_RATE)

    # 应该使用自定义群体基线
    assert limits.is_personalized is False
    assert limits.ucl == 105
    assert limits.lcl == 65


def test_sigma_control_limit_type():
    """测试SIGMA类型控制限计算"""
    builder = BaselineBuilder()
    base_time = datetime.now()
    # 创建波动较大的数据
    signals = [
        make_vital_sign(
            base_time + timedelta(minutes=i),
            heart_rate=75.0 + (i % 10 - 5),  # 波动±5
        )
        for i in range(30)
    ]

    config = EWMAConfig(
        lambda_decay=0.3,
        sigma_multiplier=2.0,  # 2-sigma
        limit_type=ControlLimitType.SIGMA,
    )
    limits = builder.build_baseline(signals, VitalType.HEART_RATE, config)

    # 均值约75, 2-sigma约±10
    assert 70 < limits.center_line < 80
    assert limits.ucl - limits.center_line < 15
    assert limits.center_line - limits.lcl < 15

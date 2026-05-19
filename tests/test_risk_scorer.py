"""测试风险评分聚合器"""

import pytest
from datetime import datetime

from src.risk_scorer import RiskScorer, RiskScoreConfig
from src.models import VitalType, AnomalyType, AnomalyEvent, RiskLevel


class TestRiskScorer:
    """风险评分聚合器测试"""

    def setup_method(self):
        """每个测试方法前初始化"""
        self.scorer = RiskScorer()

    def test_aggregate_score_all_zero(self):
        """测试全零输入"""
        ewma_scores = {vt: 0.0 for vt in VitalType}
        morphology_scores = {vt: 0.0 for vt in VitalType}

        score = self.scorer.aggregate_score(ewma_scores, morphology_scores)
        assert score == 0.0

    def test_aggregate_score_single_high(self):
        """测试单指标最高异常"""
        ewma_scores = {vt: 0.0 for vt in VitalType}
        morphology_scores = {vt: 0.0 for vt in VitalType}

        ewma_scores[VitalType.HEART_RATE] = 10.0
        morphology_scores[VitalType.HEART_RATE] = 10.0

        score = self.scorer.aggregate_score(ewma_scores, morphology_scores)
        # 心率权重0.30，单指标满分10 * 0.5(ewma) + 10 * 0.5(morph) = 10
        # 10 * 0.3 * 10 = 30 (ewma) + 30 (morph)
        assert 25 <= score <= 35

    def test_aggregate_score_all_max(self):
        """测试全指标最高异常"""
        ewma_scores = {vt: 10.0 for vt in VitalType}
        morphology_scores = {vt: 10.0 for vt in VitalType}

        score = self.scorer.aggregate_score(ewma_scores, morphology_scores)
        # 各指标10分，满权重，应接近100
        assert score >= 90

    def test_get_risk_level_low(self):
        """测试低风险"""
        assert self.scorer.get_risk_level(10) == RiskLevel.LOW
        assert self.scorer.get_risk_level(19) == RiskLevel.LOW

    def test_get_risk_level_medium(self):
        """测试中风险"""
        assert self.scorer.get_risk_level(20) == RiskLevel.MEDIUM
        assert self.scorer.get_risk_level(49) == RiskLevel.MEDIUM

    def test_get_risk_level_high(self):
        """测试高风险"""
        assert self.scorer.get_risk_level(50) == RiskLevel.HIGH
        assert self.scorer.get_risk_level(74) == RiskLevel.HIGH

    def test_get_risk_level_critical(self):
        """测试危重风险"""
        assert self.scorer.get_risk_level(75) == RiskLevel.CRITICAL
        assert self.scorer.get_risk_level(100) == RiskLevel.CRITICAL

    def test_compute_ewma_score_no_breach(self):
        """测试无违规"""
        score = self.scorer.compute_ewma_score(0, 0.0)
        assert score == 0.0

    def test_compute_ewma_score_single_breach(self):
        """测试单次违规"""
        score = self.scorer.compute_ewma_score(1, 1.0)
        assert score > 0

    def test_compute_ewma_score_multiple_breaches(self):
        """测试多次违规"""
        score1 = self.scorer.compute_ewma_score(1, 1.0)
        score2 = self.scorer.compute_ewma_score(5, 1.0)
        assert score2 > score1

    def test_compute_ewma_score_max_cap(self):
        """测试评分上限"""
        score = self.scorer.compute_ewma_score(100, 100.0)
        assert score <= 10.0

    def test_compute_morphology_score_no_events(self):
        """测试无形态异常"""
        score = self.scorer.compute_morphology_score([])
        assert score == 0.0

    def test_compute_morphology_score_single_event(self):
        """测试单异常事件"""
        events = [
            AnomalyEvent(
                start_time=datetime.now(),
                end_time=None,
                anomaly_type=AnomalyType.SLOPE_CHANGE,
                vital_type=VitalType.HEART_RATE,
                severity_score=5.0,
                description="test",
            )
        ]
        score = self.scorer.compute_morphology_score(events)
        assert score > 0

    def test_compute_morphology_score_multiple_events(self):
        """测试多异常事件"""
        events = [
            AnomalyEvent(
                start_time=datetime.now(),
                end_time=None,
                anomaly_type=AnomalyType.SLOPE_CHANGE,
                vital_type=VitalType.HEART_RATE,
                severity_score=5.0,
                description="test",
            )
            for _ in range(5)
        ]
        score = self.scorer.compute_morphology_score(events)
        assert score > 5.0  # 多事件应放大评分

    def test_score_per_vital_combined(self):
        """测试单体征类型综合评分"""
        events = [
            AnomalyEvent(
                start_time=datetime.now(),
                end_time=None,
                anomaly_type=AnomalyType.SLOPE_CHANGE,
                vital_type=VitalType.HEART_RATE,
                severity_score=7.0,
                description="test",
            )
        ]
        score = self.scorer.score_per_vital(
            VitalType.HEART_RATE,
            num_ewma_breaches=2,
            max_ewma_deviation=2.0,
            morphology_events=events,
        )
        assert score > 0

    def test_custom_weights(self):
        """测试自定义权重"""
        config = RiskScoreConfig(
            weights={
                VitalType.HEART_RATE: 0.5,
                VitalType.OXYGEN_SATURATION: 0.5,
            }
        )
        scorer = RiskScorer(config)

        ewma_scores = {
            VitalType.HEART_RATE: 10.0,
            VitalType.OXYGEN_SATURATION: 0.0,
        }
        morphology_scores = {vt: 0.0 for vt in VitalType}

        score = scorer.aggregate_score(ewma_scores, morphology_scores)
        # 心率权重0.5，EWMA 10分，morph 0分
        # 0.5 * 0.5 * 10 * 10 + 0.5 * 0 * 10 = 25
        assert 20 <= score <= 30

    def test_score_bounds(self):
        """测试评分边界"""
        scorer = RiskScorer()

        ewma_scores = {vt: 100.0 for vt in VitalType}
        morphology_scores = {vt: 100.0 for vt in VitalType}

        score = scorer.aggregate_score(ewma_scores, morphology_scores)
        assert score <= 100.0

        ewma_scores = {vt: -100.0 for vt in VitalType}
        morphology_scores = {vt: -100.0 for vt in VitalType}

        score = scorer.aggregate_score(ewma_scores, morphology_scores)
        assert score >= 0.0
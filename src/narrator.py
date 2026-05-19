"""LLM叙事层 - LLM Narrative Layer

将形态异常事件转译为麻醉科听得懂的临床叙事文本。
- NarratorProtocol: 叙事接口协议
- MockNarrator: 基于预设模板的模拟叙事器
- LLMNarrator: 真实LLM调用接口（预留）
"""

from abc import ABC, abstractmethod
from typing import Optional, List, Protocol

from .models import AnomalyEvent, AnomalyType, VitalType


class NarratorProtocol(Protocol):
    """叙事器接口协议"""

    def describe_anomaly(self, event: AnomalyEvent) -> str:
        """将单个异常事件转译为叙事文本"""
        ...

    def describe_anomalies(self, events: List[AnomalyEvent]) -> str:
        """将异常事件列表转译为完整叙事报告"""
        ...


class MockNarrator:
    """模拟叙事器 - 基于预设模板将形态异常转为临床叙事

    模板覆盖4种异常类型（斜率变化/振荡/骤降/漂移）+ 组合异常，
    输出符合麻醉科习惯的中文临床叙事。
    """

    # 各体征类型的中文名称
    VITAL_NAMES = {
        VitalType.HEART_RATE: "心率",
        VitalType.BLOOD_PRESSURE_SYSTOLIC: "收缩压",
        VitalType.BLOOD_PRESSURE_DIASTOLIC: "舒张压",
        VitalType.OXYGEN_SATURATION: "血氧饱和度",
        VitalType.TEMPERATURE: "体温",
    }

    # 异常类型的中文描述前缀
    ANOMALY_PREFIX = {
        AnomalyType.SLOPE_CHANGE: "斜率变化",
        AnomalyType.OSCILLATION: "振荡波动",
        AnomalyType.SUDDEN_DROP: "骤降",
        AnomalyType.DRIFT: "漂移",
        AnomalyType.COMBINED: "复合异常",
        AnomalyType.NORMAL: "正常",
    }

    def __init__(self, verbose: bool = False):
        """
        Args:
            verbose: 是否输出详细信息
        """
        self.verbose = verbose

    def _get_vital_name(self, vital_type: VitalType) -> str:
        """获取体征类型的中文名称"""
        return self.VITAL_NAMES.get(vital_type, str(vital_type.value))

    def _get_anomaly_prefix(self, anomaly_type: AnomalyType) -> str:
        """获取异常类型的中文前缀"""
        return self.ANOMALY_PREFIX.get(anomaly_type, "异常")

    def _format_time(self, event: AnomalyEvent) -> str:
        """格式化时间信息"""
        if hasattr(event.start_time, 'strftime'):
            return event.start_time.strftime("%H:%M:%S")
        return str(event.start_time)

    def _build_slope_change_narrative(self, event: AnomalyEvent) -> str:
        """构建斜率变化（先快后慢型）叙事"""
        vital = self._get_vital_name(event.vital_type)
        details = event.details
        time_str = self._format_time(event)

        # 获取关键数值
        max_slope_before = details.get("max_slope_before", 0)
        min_slope_after = details.get("min_slope_after", 0)
        turning_points = details.get("num_turning_points", 1)

        # 严重程度描述
        if event.severity_score >= 8:
            severity_desc = "显著"
        elif event.severity_score >= 5:
            severity_desc = "中等"
        else:
            severity_desc = "轻微"

        narrative = (
            f"【{time_str}】{vital}出现{severity_desc}斜率变化："
            f"检测到{turning_points}个转折点，"
            f"前期呈现上升趋势（斜率{abs(max_slope_before):.2f}），"
            f"随后转为下降趋势（斜率{min_slope_after:.2f}）。"
            f"需关注{vital}的后续变化，警惕心功能异常或循环波动。"
        )

        if self.verbose:
            narrative += f" [原始数据: {details}]"

        return narrative

    def _build_oscillation_narrative(self, event: AnomalyEvent) -> str:
        """构建振荡波动叙事"""
        vital = self._get_vital_name(event.vital_type)
        details = event.details
        time_str = self._format_time(event)

        dominant_freq = details.get("dominant_frequency", 0)
        oscillation_ratio = details.get("oscillation_ratio", 0)
        freq_band = details.get("frequency_band", "unknown")

        # 频率带描述
        if freq_band == "high":
            band_desc = "高频"
            cause_hint = "可能与呼吸机参数设置或交感神经兴奋有关"
        else:
            band_desc = "低频"
            cause_hint = "可能与压力反射或容量变化有关"

        narrative = (
            f"【{time_str}】{vital}出现{band_desc}振荡波动："
            f"主频{dominant_freq:.3f}Hz，振荡强度比{oscillation_ratio:.2f}。"
            f"{cause_hint}。"
            f"建议检查呼吸参数设置及患者应激状态。"
        )

        if self.verbose:
            narrative += f" [原始数据: {details}]"

        return narrative

    def _build_sudden_drop_narrative(self, event: AnomalyEvent) -> str:
        """构建骤降叙事"""
        vital = self._get_vital_name(event.vital_type)
        details = event.details
        time_str = self._format_time(event)

        max_drop = details.get("max_drop_magnitude", 0)
        num_points = details.get("num_drop_points", 1)
        drop_indices = details.get("drop_indices", [])

        narrative = (
            f"【{time_str}】⚠️ {vital}发生骤降："
            f"检测到{max_drop:.1f}单位的最大跌幅，"
            f"涉及{num_points}个时间点。"
            f"需立即排查：出血、迷走反射、麻醉深度过深或设备故障。"
        )

        if self.verbose:
            narrative += f" [下降点索引: {drop_indices}]"

        return narrative

    def _build_drift_narrative(self, event: AnomalyEvent) -> str:
        """构建漂移叙事"""
        vital = self._get_vital_name(event.vital_type)
        details = event.details
        time_str = self._format_time(event)

        drift_slope = details.get("drift_slope", 0)
        relative_slope = details.get("relative_slope", 0)
        mean_value = details.get("mean_value", 0)

        # 漂移方向
        if drift_slope > 0:
            direction = "上升"
            cause_hint = "可能与输液过多、应激反应或体温升高有关"
        else:
            direction = "下降"
            cause_hint = "可能与血容量不足、镇静加深或代谢减慢有关"

        narrative = (
            f"【{time_str}】{vital}呈现慢性{direction}漂移："
            f"均值{mean_value:.1f}，漂移率{relative_slope:.4f}，"
            f"累计偏移约{drift_slope * 10:.1f}单位/10分钟。"
            f"{cause_hint}。"
            f"建议密切监测，必要时调整治疗方案。"
        )

        if self.verbose:
            narrative += f" [原始数据: {details}]"

        return narrative

    def _build_combined_narrative(self, event: AnomalyEvent) -> str:
        """构建组合异常叙事"""
        vital = self._get_vital_name(event.vital_type)
        time_str = self._format_time(event)

        # 从details中提取各组合类型的描述
        sub_anomalies = []
        if event.details.get("slope_change"):
            sub_anomalies.append("斜率变化")
        if event.details.get("oscillation"):
            sub_anomalies.append("振荡")
        if event.details.get("sudden_drop"):
            sub_anomalies.append("骤降")
        if event.details.get("drift"):
            sub_anomalies.append("漂移")

        sub_desc = "+".join(sub_anomalies) if sub_anomalies else "多型态异常"

        narrative = (
            f"【{time_str}】⚠️ {vital}出现复合异常：{sub_desc}。"
            f"综合严重程度评分{event.severity_score:.0f}/10，"
            f"提示多种病理生理机制叠加。"
            f"建议全面评估患者状态，考虑多指标联合分析。"
        )

        if self.verbose:
            narrative += f" [组合详情: {event.details}]"

        return narrative

    def describe_anomaly(self, event: AnomalyEvent) -> str:
        """将单个异常事件转译为叙事文本"""
        if event.anomaly_type == AnomalyType.SLOPE_CHANGE:
            return self._build_slope_change_narrative(event)
        elif event.anomaly_type == AnomalyType.OSCILLATION:
            return self._build_oscillation_narrative(event)
        elif event.anomaly_type == AnomalyType.SUDDEN_DROP:
            return self._build_sudden_drop_narrative(event)
        elif event.anomaly_type == AnomalyType.DRIFT:
            return self._build_drift_narrative(event)
        elif event.anomaly_type == AnomalyType.COMBINED:
            return self._build_combined_narrative(event)
        elif event.anomaly_type == AnomalyType.NORMAL:
            return f"【{self._format_time(event)}】{self._get_vital_name(event.vital_type)}处于正常范围。"
        else:
            return f"【{self._format_time(event)}】{self._get_vital_name(event.vital_type)}发生未知类型异常（评分{event.severity_score:.0f}）。"

    def describe_anomalies(self, events: List[AnomalyEvent]) -> str:
        """将异常事件列表转译为完整叙事报告"""
        if not events:
            return "术中各生命体征监测正常，未检测到显著异常。"

        # 按时间排序
        sorted_events = sorted(events, key=lambda e: e.start_time)

        # 分类统计
        critical_events = [e for e in sorted_events if e.severity_score >= 8]
        high_risk_events = [e for e in sorted_events if 5 <= e.severity_score < 8]
        medium_events = [e for e in sorted_events if 3 <= e.severity_score < 5]
        low_events = [e for e in sorted_events if e.severity_score < 3]

        # 构建报告
        report_lines = ["=" * 50]
        report_lines.append("术中风险叙事报告")
        report_lines.append("=" * 50)

        # 概览统计
        report_lines.append(f"\n【统计概览】")
        report_lines.append(f"  总异常事件：{len(sorted_events)}")
        if critical_events:
            report_lines.append(f"  ⚠️ 危急：{len(critical_events)}")
        if high_risk_events:
            report_lines.append(f"  🔴 高危：{len(high_risk_events)}")
        if medium_events:
            report_lines.append(f"  🟡 中危：{len(medium_events)}")
        if low_events:
            report_lines.append(f"  🟢 低危：{len(low_events)}")

        # 详细叙事
        report_lines.append(f"\n【异常事件详细叙事】\n")

        for event in sorted_events:
            # 按严重程度添加标记
            if event.severity_score >= 8:
                prefix = "🔴 [危急]"
            elif event.severity_score >= 5:
                prefix = "🟠 [高危]"
            elif event.severity_score >= 3:
                prefix = "🟡 [中危]"
            else:
                prefix = "🟢 [低危]"

            narrative = self.describe_anomaly(event)
            report_lines.append(f"{prefix} {narrative}\n")

        # 总结建议
        report_lines.append("-" * 50)
        report_lines.append("【临床建议】")

        if critical_events:
            report_lines.append("检测到危急事件，建议立即进行临床评估和干预。")
        elif high_risk_events:
            report_lines.append("检测到高危异常，建议加强监护并准备必要时干预。")
        elif medium_events:
            report_lines.append("检测到中危异常，建议密切随访和动态评估。")
        else:
            report_lines.append("整体风险可控，继续常规监护。")

        report_lines.append("=" * 50)

        return "\n".join(report_lines)


class LLMNarrator:
    """LLM叙事器 - 调用真实LLM API进行叙事（预留接口）

    支持传入API key调用真实LLM，默认使用MockNarrator。
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-3-sonnet-20240229",
        base_url: str = "https://api.anthropic.com",
        verbose: bool = False,
    ):
        """
        Args:
            api_key: LLM API密钥，如不提供则降级为MockNarrator
            model: 使用的模型名称
            base_url: API基础URL
            verbose: 是否输出详细信息
        """
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.verbose = verbose

        # 如无API key，降级到MockNarrator
        if not api_key:
            import warnings
            warnings.warn("未提供API key，LLMNarrator降级为MockNarrator模式")
            self._mock = MockNarrator(verbose=verbose)
        else:
            self._mock = None

    def _build_prompt(self, event: AnomalyEvent) -> str:
        """构建LLM提示词"""
        vital_names = {
            VitalType.HEART_RATE: "心率",
            VitalType.BLOOD_PRESSURE_SYSTOLIC: "收缩压",
            VitalType.BLOOD_PRESSURE_DIASTOLIC: "舒张压",
            VitalType.OXYGEN_SATURATION: "血氧饱和度",
            VitalType.TEMPERATURE: "体温",
        }
        anomaly_names = {
            AnomalyType.SLOPE_CHANGE: "斜率变化（先快后慢）",
            AnomalyType.OSCILLATION: "振荡波动",
            AnomalyType.SUDDEN_DROP: "骤降",
            AnomalyType.DRIFT: "均值漂移",
            AnomalyType.COMBINED: "复合异常",
        }

        vital = vital_names.get(event.vital_type, str(event.vital_type))
        anomaly = anomaly_names.get(event.anomaly_type, str(event.anomaly_type))
        time_str = event.start_time.strftime("%H:%M:%S") if hasattr(event.start_time, 'strftime') else str(event.start_time)

        prompt = f"""作为麻醉科临床叙事助手，请将以下术中生命体征异常事件转译为简洁的临床叙事。

异常事件：
- 时间：{time_str}
- 体征类型：{vital}
- 异常类型：{anomaly}
- 严重程度评分：{event.severity_score}/10
- 详细描述：{event.description}

请用麻醉科医生能听懂的方式描述这个异常，包括：
1. 异常的具体表现
2. 可能的临床意义
3. 建议的关注点

要求：叙事简洁专业，符合中文临床习惯，不超过100字。"""

        return prompt

    def _call_llm(self, prompt: str) -> str:
        """调用LLM API"""
        import os
        import http.client
        import json

        # 构建请求
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "anthropic-dangerous-direct-browser-access": "true",
        }

        payload = {
            "model": self.model,
            "max_tokens": 200,
            "messages": [
                {"role": "user", "content": prompt}
            ]
        }

        # 解析base_url
        if "://" in self.base_url:
            host_path = self.base_url.split("://")[1]
            host = host_path.split("/")[0]
            path = "/" + "/".join(host_path.split("/")[1:]) if "/" in host_path else "/"
        else:
            host = self.base_url
            path = "/"

        conn = http.client.HTTPSConnection(host, timeout=30)
        try:
            conn.request("POST", path, json.dumps(payload), headers)
            response = conn.getresponse()
            result = json.loads(response.read().decode())

            if response.status != 200:
                raise Exception(f"API调用失败: {response.status} - {result}")

            return result["content"][0]["text"]
        finally:
            conn.close()

    def describe_anomaly(self, event: AnomalyEvent) -> str:
        """将单个异常事件转译为叙事文本"""
        if not self.api_key:
            return self._mock.describe_anomaly(event)

        try:
            prompt = self._build_prompt(event)
            return self._call_llm(prompt)
        except Exception as e:
            if self.verbose:
                import warnings
                warnings.warn(f"LLM调用失败: {e}，降级为MockNarrator")
            return self._mock.describe_anomaly(event)

    def describe_anomalies(self, events: List[AnomalyEvent]) -> str:
        """将异常事件列表转译为完整叙事报告"""
        if not self.api_key:
            return self._mock.describe_anomalies(events)

        # 对于批量事件，逐个调用LLM然后汇总
        narratives = [self.describe_anomaly(e) for e in events]
        return "\n\n".join(narratives)


def create_narrator(
    mock: bool = True,
    api_key: Optional[str] = None,
    verbose: bool = False,
) -> NarratorProtocol:
    """工厂函数：创建叙事器实例

    Args:
        mock: 是否使用Mock模式（True时忽略api_key）
        api_key: LLM API密钥
        verbose: 是否输出详细信息

    Returns:
        NarratorProtocol实例
    """
    if mock or not api_key:
        return MockNarrator(verbose=verbose)
    return LLMNarrator(api_key=api_key, verbose=verbose)
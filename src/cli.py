"""CLI入口 - Command Line Interface"""

import os
import sys
import time
from datetime import datetime
from pathlib import Path

import click
import rich
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import csv
import json
import numpy as np
from jinja2 import Environment, FileSystemLoader

from src.data_generator import generate_batch, MonitorDataGenerator
from src.models import AnomalyType, VitalType, VitalSign
from src.ewma_engine import EWMAEngine, EWMAConfig, ControlLimitType
from src.baseline_builder import BaselineBuilder
from src.morphology_detector import classify_anomaly
from src.risk_scorer import RiskScorer, RiskScoreConfig
from src.narrator import create_narrator, MockNarrator


console = Console()


def _analyze_csv_file(input_path: str, baseline_minutes: int, ewma_lambda: float) -> tuple:
    """分析CSV文件，返回(anomaly_events, analysis_results, max_risk)

    这是analyze命令的核心逻辑，提取出来供run-pipeline直接调用。
    """
    # 读取CSV
    vital_signs = []
    patient_meta = {}
    with open(input_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i == 0:
                patient_meta = {
                    "patient_id": row.get("patient_id", ""),
                    "surgery_type": row.get("surgery_type", ""),
                    "anesthesia_method": row.get("anesthesia_method", ""),
                    "bmi": row.get("bmi", ""),
                    "comorbidities": row.get("comorbidities", ""),
                }
            vs = VitalSign(
                timestamp=datetime.fromisoformat(row["timestamp"]),
                heart_rate=float(row["heart_rate"]),
                blood_pressure_systolic=float(row["blood_pressure_systolic"]),
                blood_pressure_diastolic=float(row["blood_pressure_diastolic"]),
                oxygen_saturation=float(row["oxygen_saturation"]),
                temperature=float(row["temperature"]),
            )
            vital_signs.append(vs)

    if not vital_signs:
        return [], [], 0.0

    # 分割术前/术中数据
    baseline_size = min(baseline_minutes, len(vital_signs) // 3)
    preop_signals = vital_signs[:baseline_size]
    intraop_signals = vital_signs[baseline_size:]

    # 建立个体化基线
    baseline_builder = BaselineBuilder()
    ewma_config = EWMAConfig(lambda_decay=ewma_lambda, sigma_multiplier=3.0)
    baseline_limits = baseline_builder.get_personalized_limits(preop_signals, ewma_config)

    # 初始化分析引擎
    risk_scorer = RiskScorer()

    # 分析每个体征类型
    all_anomaly_events = []
    analysis_results = []

    for vital_type in VitalType:
        # 提取值序列
        preop_values = np.array([vs.get_value(vital_type) for vs in preop_signals])
        intraop_values = np.array([vs.get_value(vital_type) for vs in intraop_signals])

        # EWMA分析
        ewma_engine = EWMAEngine(ewma_config)
        ewma_result = ewma_engine.compute_ewma(
            intraop_values,
            [vs.timestamp.isoformat() for vs in intraop_signals],
        )
        breaches = ewma_engine.detect_breaches(ewma_result)

        # 形态异常检测
        morphology_results = classify_anomaly(vital_type, intraop_values)

        # 计算该体征的EWMA评分
        ewma_score = 0.0
        if breaches:
            max_deviation = max(b.deviation for b in breaches)
            ewma_score = risk_scorer.compute_ewma_score(len(breaches), max_deviation)

        # 形态评分
        morph_score = 0.0
        for morph_result in morphology_results:
            events = []
            from src.models import AnomalyEvent
            event = AnomalyEvent(
                start_time=intraop_signals[0].timestamp,
                end_time=intraop_signals[-1].timestamp,
                anomaly_type=morph_result.anomaly_type,
                vital_type=vital_type,
                severity_score=morph_result.severity_score,
                description=f"{vital_type.value} {morph_result.anomaly_type.value}",
                details=morph_result.details,
            )
            events.append(event)
            all_anomaly_events.append(event)

            event_score = risk_scorer.compute_morphology_score(events)
            morph_score = max(morph_score, event_score)

        # 综合评分
        combined_score = risk_scorer.aggregate_score(
            {vital_type: ewma_score},
            {vital_type: morph_score},
        )

        baseline_limit = baseline_limits.get(vital_type)
        analysis_results.append({
            "vital_type": vital_type,
            "baseline": baseline_limit,
            "ewma_score": ewma_score,
            "morph_score": morph_score,
            "combined_score": combined_score,
            "num_breaches": len(breaches),
            "morphology_detections": morphology_results,
        })

    # 按严重程度排序
    analysis_results.sort(key=lambda x: x["combined_score"], reverse=True)

    # 总体风险评估
    overall_scores = [r["combined_score"] for r in analysis_results]
    max_risk = max(overall_scores) if overall_scores else 0.0

    return all_anomaly_events, analysis_results, max_risk


def _narrate_csv_file(input_path: str, mock: bool, llm_api_key: str, verbose: bool) -> str:
    """为CSV文件生成叙事报告，返回报告字符串。

    这是narrate命令的核心逻辑，提取出来供run-pipeline直接调用。
    """
    # 创建叙事器
    narrator = create_narrator(mock=mock, api_key=llm_api_key, verbose=verbose)

    # 读取CSV
    vital_signs = []
    with open(input_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            vs = VitalSign(
                timestamp=datetime.fromisoformat(row["timestamp"]),
                heart_rate=float(row["heart_rate"]),
                blood_pressure_systolic=float(row["blood_pressure_systolic"]),
                blood_pressure_diastolic=float(row["blood_pressure_diastolic"]),
                oxygen_saturation=float(row["oxygen_saturation"]),
                temperature=float(row["temperature"]),
            )
            vital_signs.append(vs)

    if not vital_signs:
        return "CSV文件为空或格式错误"

    # 分析异常
    from src.baseline_builder import BaselineBuilder
    from src.ewma_engine import EWMAEngine, EWMAConfig
    from src.morphology_detector import classify_anomaly

    baseline_size = min(30, len(vital_signs) // 3)
    preop_signals = vital_signs[:baseline_size]
    intraop_signals = vital_signs[baseline_size:]

    ewma_config = EWMAConfig(lambda_decay=0.3, sigma_multiplier=3.0)
    baseline_builder = BaselineBuilder()
    baseline_limits = baseline_builder.get_personalized_limits(preop_signals, ewma_config)

    # 检测异常
    all_anomaly_events = []
    for vital_type in VitalType:
        intraop_values = np.array([vs.get_value(vital_type) for vs in intraop_signals])

        # EWMA检测
        ewma_engine = EWMAEngine(ewma_config)
        ewma_result = ewma_engine.compute_ewma(
            intraop_values,
            [vs.timestamp.isoformat() for vs in intraop_signals],
        )
        breaches = ewma_engine.detect_breaches(ewma_result)

        # 形态检测
        morphology_results = classify_anomaly(vital_type, intraop_values)

        for morph_result in morphology_results:
            from src.models import AnomalyEvent
            event = AnomalyEvent(
                start_time=intraop_signals[0].timestamp,
                end_time=intraop_signals[-1].timestamp,
                anomaly_type=morph_result.anomaly_type,
                vital_type=vital_type,
                severity_score=morph_result.severity_score,
                description=f"{vital_type.value} {morph_result.anomaly_type.value}",
                details=morph_result.details,
            )
            all_anomaly_events.append(event)

    # 生成叙事报告
    report = narrator.describe_anomalies(all_anomaly_events)
    return report


@click.group()
@click.version_option(version="1.0.0")
def main():
    """术中风险时序预警系统 - Surgical Risk Forecaster

    采集模拟监护仪时序数据，用EWMA控制图建立个体化基线，
    检测形态异常拐点，LLM将异常形态转译为麻醉科听得懂的叙事。
    """
    pass


@main.command("generate")
@click.option(
    "--cases",
    "-n",
    type=int,
    default=10,
    help="生成病例数量（默认: 10）",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    default=None,
    help="输出目录路径（默认: data/）",
)
@click.option(
    "--seed",
    "-s",
    type=int,
    default=42,
    help="随机种子（默认: 42）",
)
@click.option(
    "--duration",
    "-d",
    type=int,
    default=120,
    help="每病例持续时间（分钟，默认: 120）",
)
def generate(cases: int, output: str, seed: int, duration: int):
    """生成模拟监护仪数据

    生成n个病例的模拟监护数据，输出到CSV文件。

    示例:
        python -m src.cli generate --cases 10 --seed 42
        python -m src.cli generate -n 5 -o data/my_cases/ -s 123
    """
    if output is None:
        output = "data"
    else:
        output = str(output)

    # 确保输出目录存在
    os.makedirs(output, exist_ok=True)

    console.print(f"\n[bold cyan]术中风险时序预警系统 - 数据生成器[/bold cyan]")
    console.print(f"[dim]病例数: {cases} | 输出目录: {output} | 随机种子: {seed} | 持续时间: {duration}分钟[/dim]\n")

    # 统计信息
    stats = {
        "total": cases,
        "normal": 0,
        "slope_change": 0,
        "oscillation": 0,
        "sudden_drop": 0,
        "drift": 0,
        "combined": 0,
    }

    start_time = time.time()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        # 主任务
        main_task = progress.add_task("[cyan]生成病例数据...", total=cases)

        generated_files = generate_batch(
            n_cases=cases,
            output_dir=output,
            seed=seed,
            duration_minutes=duration,
        )

        # 读取生成的CSV统计异常情况
        import csv
        for csv_path in generated_files:
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    anomaly_type = row.get("anomaly_type", "")
                    if anomaly_type == "slope_change":
                        stats["slope_change"] += 1
                    elif anomaly_type == "oscillation":
                        stats["oscillation"] += 1
                    elif anomaly_type == "sudden_drop":
                        stats["sudden_drop"] += 1
                    elif anomaly_type == "drift":
                        stats["drift"] += 1
                    elif anomaly_type == "combined":
                        stats["combined"] += 1
                    else:
                        stats["normal"] += 1
                    break  # 每个文件只读一次

            progress.update(main_task, advance=1)

    elapsed = time.time() - start_time

    # 输出统计摘要
    console.print("\n[bold green]生成完成![/bold green]\n")

    # 文件列表表格
    table = Table(title="生成的文件", show_header=True, header_style="bold magenta")
    table.add_column("文件名", style="cyan")
    table.add_column("路径", style="dim")

    for csv_path in generated_files:
        filename = os.path.basename(csv_path)
        table.add_row(filename, csv_path)

    console.print(table)

    # 异常统计
    anomaly_table = Table(title="异常统计摘要", show_header=True, header_style="bold magenta")
    anomaly_table.add_column("类型", style="cyan")
    anomaly_table.add_column("数量", style="yellow")
    anomaly_table.add_column("占比", style="dim")

    anomaly_types = [
        ("正常", stats["normal"]),
        ("先快后慢型", stats["slope_change"]),
        ("振荡型", stats["oscillation"]),
        ("骤降型", stats["sudden_drop"]),
        ("漂移型", stats["drift"]),
        ("组合异常", stats["combined"]),
    ]

    for name, count in anomaly_types:
        if count > 0:
            pct = count / stats["total"] * 100
            anomaly_table.add_row(name, str(count), f"{pct:.1f}%")

    console.print(anomaly_table)

    # 汇总信息
    console.print(f"\n[dim]总病例数: {stats['total']} | 异常病例: {stats['total'] - stats['normal']} | "
                   f"耗时: {elapsed:.2f}秒[/dim]")
    console.print(f"[dim]输出目录: {os.path.abspath(output)}[/dim]")


@main.command("analyze")
@click.option(
    "--input",
    "-i",
    "input_path",
    type=click.Path(exists=True),
    required=True,
    help="CSV文件路径",
)
@click.option(
    "--baseline-minutes",
    "-b",
    type=int,
    default=30,
    help="术前窗口分钟数（默认: 30）",
)
@click.option(
    "--ewma-lambda",
    "-l",
    "ewma_lambda",
    type=float,
    default=0.3,
    help="EWMA衰减参数（默认: 0.3）",
)
def analyze(input_path: str, baseline_minutes: int, ewma_lambda: float):
    """分析单个病例的监护数据

    读取CSV文件，逐分钟计算EWMA统计量和形态异常，
    输出异常事件列表到控制台。

    示例:
        python -m src.cli analyze --input data/vital_signals.csv
        python -m src.cli analyze -i data/case001.csv -b 30 -l 0.3
    """
    console.print(f"\n[bold cyan]术中风险时序预警系统 - 病例分析[/bold cyan]")
    console.print(f"[dim]输入文件: {input_path} | 术前窗口: {baseline_minutes}分钟 | EWMA λ: {ewma_lambda}[/dim]\n")

    # 读取CSV
    vital_signs = []
    patient_meta = {}
    with open(input_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i == 0:
                patient_meta = {
                    "patient_id": row.get("patient_id", ""),
                    "surgery_type": row.get("surgery_type", ""),
                    "anesthesia_method": row.get("anesthesia_method", ""),
                    "bmi": row.get("bmi", ""),
                    "comorbidities": row.get("comorbidities", ""),
                }
            vs = VitalSign(
                timestamp=datetime.fromisoformat(row["timestamp"]),
                heart_rate=float(row["heart_rate"]),
                blood_pressure_systolic=float(row["blood_pressure_systolic"]),
                blood_pressure_diastolic=float(row["blood_pressure_diastolic"]),
                oxygen_saturation=float(row["oxygen_saturation"]),
                temperature=float(row["temperature"]),
            )
            vital_signs.append(vs)

    if not vital_signs:
        console.print("[bold red]错误: CSV文件为空或格式错误[/bold red]")
        return

    console.print(f"[green]已加载 {len(vital_signs)} 条记录[/green]")
    console.print(f"[dim]患者: {patient_meta.get('patient_id', 'N/A')} | 手术: {patient_meta.get('surgery_type', 'N/A')}[/dim]\n")

    # 分割术前/术中数据
    baseline_size = min(baseline_minutes, len(vital_signs) // 3)
    preop_signals = vital_signs[:baseline_size]
    intraop_signals = vital_signs[baseline_size:]

    console.print(f"[dim]术前数据: {len(preop_signals)}条 | 术中数据: {len(intraop_signals)}条[/dim]")

    # 建立个体化基线
    baseline_builder = BaselineBuilder()
    ewma_config = EWMAConfig(lambda_decay=ewma_lambda, sigma_multiplier=3.0)
    baseline_limits = baseline_builder.get_personalized_limits(preop_signals, ewma_config)

    # 初始化分析引擎
    risk_scorer = RiskScorer()

    # 分析每个体征类型
    all_anomaly_events = []
    analysis_results = []

    for vital_type in VitalType:
        # 提取值序列
        preop_values = np.array([vs.get_value(vital_type) for vs in preop_signals])
        intraop_values = np.array([vs.get_value(vital_type) for vs in intraop_signals])

        # EWMA分析
        ewma_engine = EWMAEngine(ewma_config)
        ewma_result = ewma_engine.compute_ewma(
            intraop_values,
            [vs.timestamp.isoformat() for vs in intraop_signals],
        )
        breaches = ewma_engine.detect_breaches(ewma_result)

        # 形态异常检测
        morphology_results = classify_anomaly(vital_type, intraop_values)

        # 计算该体征的EWMA评分
        ewma_score = 0.0
        if breaches:
            max_deviation = max(b.deviation for b in breaches)
            ewma_score = risk_scorer.compute_ewma_score(len(breaches), max_deviation)

        # 形态评分
        morph_score = 0.0
        for morph_result in morphology_results:
            events = []
            from src.models import AnomalyEvent
            event = AnomalyEvent(
                start_time=intraop_signals[0].timestamp,
                end_time=intraop_signals[-1].timestamp,
                anomaly_type=morph_result.anomaly_type,
                vital_type=vital_type,
                severity_score=morph_result.severity_score,
                description=f"{vital_type.value} {morph_result.anomaly_type.value}",
                details=morph_result.details,
            )
            events.append(event)
            all_anomaly_events.append(event)

            event_score = risk_scorer.compute_morphology_score(events)
            morph_score = max(morph_score, event_score)

        # 综合评分
        combined_score = risk_scorer.aggregate_score(
            {vital_type: ewma_score},
            {vital_type: morph_score},
        )

        baseline_limit = baseline_limits.get(vital_type)
        analysis_results.append({
            "vital_type": vital_type,
            "baseline": baseline_limit,
            "ewma_score": ewma_score,
            "morph_score": morph_score,
            "combined_score": combined_score,
            "num_breaches": len(breaches),
            "morphology_detections": morphology_results,
        })

    # 按严重程度排序
    analysis_results.sort(key=lambda x: x["combined_score"], reverse=True)

    # 输出异常事件表格
    console.print("\n[bold magenta]异常事件时间轴[/bold magenta]")

    if all_anomaly_events:
        event_table = Table(show_header=True, header_style="bold magenta")
        event_table.add_column("时间", style="cyan", width=20)
        event_table.add_column("指标", style="yellow")
        event_table.add_column("类型", style="green")
        event_table.add_column("严重度", style="red", width=8)

        for event in sorted(all_anomaly_events, key=lambda e: e.start_time):
            severity_str = f"{event.severity_score:.1f}"
            event_table.add_row(
                event.start_time.strftime("%H:%M:%S"),
                event.vital_type.value,
                event.anomaly_type.value,
                severity_str,
            )
        console.print(event_table)
    else:
        console.print("[green]未检测到异常事件[/green]")

    # 输出各指标分析摘要
    console.print("\n[bold magenta]各指标分析摘要[/bold magenta]")
    summary_table = Table(show_header=True, header_style="bold magenta")
    summary_table.add_column("指标", style="cyan")
    summary_table.add_column("基线中心", style="yellow", width=10)
    summary_table.add_column("控制限(UCL/LCL)", style="yellow", width=15)
    summary_table.add_column("EWMA评分", style="red", width=10)
    summary_table.add_column("形态评分", style="red", width=10)
    summary_table.add_column("综合评分", style="red", width=10)

    for result in analysis_results:
        vt = result["vital_type"]
        bl = result["baseline"]
        summary_table.add_row(
            vt.value,
            f"{bl.center_line:.1f}" if bl else "N/A",
            f"{bl.ucl:.1f}/{bl.lcl:.1f}" if bl else "N/A",
            f"{result['ewma_score']:.1f}",
            f"{result['morph_score']:.1f}",
            f"{result['combined_score']:.1f}",
        )
    console.print(summary_table)

    # 总体风险评估
    overall_scores = [r["combined_score"] for r in analysis_results]
    max_risk = max(overall_scores) if overall_scores else 0.0
    risk_level = risk_scorer.get_risk_level(max_risk)

    console.print(f"\n[bold]总体风险等级: {risk_level.value.upper()}[/bold]")
    console.print(f"[dim]最高综合评分: {max_risk:.1f}/100[/dim]")


@main.command("batch-analyze")
@click.option(
    "--input-dir",
    "-d",
    type=click.Path(exists=True),
    required=True,
    help="CSV文件所在目录",
)
@click.option(
    "--output-json",
    "-o",
    type=click.Path(),
    default=None,
    help="可选输出JSON路径",
)
@click.option(
    "--baseline-minutes",
    "-b",
    type=int,
    default=30,
    help="术前窗口分钟数（默认: 30）",
)
@click.option(
    "--ewma-lambda",
    "-l",
    "ewma_lambda",
    type=float,
    default=0.3,
    help="EWMA衰减参数（默认: 0.3）",
)
def batch_analyze(input_dir: str, output_json: str, baseline_minutes: int, ewma_lambda: float):
    """批量分析多个病例的监护数据

    读取目录下的所有CSV文件，批量分析，
    输出汇总统计（各指标异常频率/高风险病例列表）。

    示例:
        python -m src.cli batch-analyze --input-dir data/
        python -m src.cli batch-analyze -d data/ -o results.json
    """
    console.print(f"\n[bold cyan]术中风险时序预警系统 - 批量分析[/bold cyan]")
    console.print(f"[dim]输入目录: {input_dir} | 术前窗口: {baseline_minutes}分钟 | EWMA λ: {ewma_lambda}[/dim]\n")

    # 查找所有CSV文件
    csv_files = sorted(Path(input_dir).glob("*.csv"))
    if not csv_files:
        console.print("[bold red]错误: 目录中未找到CSV文件[/bold red]")
        return

    console.print(f"[green]找到 {len(csv_files)} 个CSV文件[/green]\n")

    # 批量分析结果
    all_results = []
    case_summaries = []

    ewma_config = EWMAConfig(lambda_decay=ewma_lambda, sigma_multiplier=3.0)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("[cyan]批量分析中...", total=len(csv_files))

        for csv_path in csv_files:
            try:
                # 读取CSV
                vital_signs = []
                patient_meta = {}
                with open(csv_path, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for i, row in enumerate(reader):
                        if i == 0:
                            patient_meta = {
                                "patient_id": row.get("patient_id", ""),
                                "surgery_type": row.get("surgery_type", ""),
                                "anesthesia_method": row.get("anesthesia_method", ""),
                                "bmi": row.get("bmi", ""),
                                "comorbidities": row.get("comorbidities", ""),
                            }
                        vs = VitalSign(
                            timestamp=datetime.fromisoformat(row["timestamp"]),
                            heart_rate=float(row["heart_rate"]),
                            blood_pressure_systolic=float(row["blood_pressure_systolic"]),
                            blood_pressure_diastolic=float(row["blood_pressure_diastolic"]),
                            oxygen_saturation=float(row["oxygen_saturation"]),
                            temperature=float(row["temperature"]),
                        )
                        vital_signs.append(vs)

                if not vital_signs:
                    progress.advance(task)
                    continue

                # 分割术前/术中数据
                baseline_size = min(baseline_minutes, len(vital_signs) // 3)
                preop_signals = vital_signs[:baseline_size]
                intraop_signals = vital_signs[baseline_size:]

                # 建立个体化基线
                baseline_builder = BaselineBuilder()
                baseline_limits = baseline_builder.get_personalized_limits(preop_signals, ewma_config)
                risk_scorer = RiskScorer()

                # 分析每个体征类型
                all_anomaly_events = []
                max_combined_score = 0.0

                for vital_type in VitalType:
                    preop_values = np.array([vs.get_value(vital_type) for vs in preop_signals])
                    intraop_values = np.array([vs.get_value(vital_type) for vs in intraop_signals])

                    ewma_engine = EWMAEngine(ewma_config)
                    ewma_result = ewma_engine.compute_ewma(
                        intraop_values,
                        [vs.timestamp.isoformat() for vs in intraop_signals],
                    )
                    breaches = ewma_engine.detect_breaches(ewma_result)

                    morphology_results = classify_anomaly(vital_type, intraop_values)

                    ewma_score = 0.0
                    if breaches:
                        max_deviation = max(b.deviation for b in breaches)
                        ewma_score = risk_scorer.compute_ewma_score(len(breaches), max_deviation)

                    morph_score = 0.0
                    for morph_result in morphology_results:
                        from src.models import AnomalyEvent
                        event = AnomalyEvent(
                            start_time=intraop_signals[0].timestamp,
                            end_time=intraop_signals[-1].timestamp,
                            anomaly_type=morph_result.anomaly_type,
                            vital_type=vital_type,
                            severity_score=morph_result.severity_score,
                            description=f"{vital_type.value} {morph_result.anomaly_type.value}",
                            details=morph_result.details,
                        )
                        all_anomaly_events.append(event)
                        event_score = risk_scorer.compute_morphology_score([event])
                        morph_score = max(morph_score, event_score)

                    combined_score = risk_scorer.aggregate_score(
                        {vital_type: ewma_score},
                        {vital_type: morph_score},
                    )
                    max_combined_score = max(max_combined_score, combined_score)

                # 风险等级
                risk_level = risk_scorer.get_risk_level(max_combined_score)

                # 统计各类异常
                anomaly_counts = {"slope_change": 0, "oscillation": 0, "sudden_drop": 0, "drift": 0}
                for event in all_anomaly_events:
                    if event.anomaly_type.value in anomaly_counts:
                        anomaly_counts[event.anomaly_type.value] += 1

                case_summary = {
                    "file": str(csv_path.name),
                    "patient_id": patient_meta.get("patient_id", ""),
                    "surgery_type": patient_meta.get("surgery_type", ""),
                    "risk_score": max_combined_score,
                    "risk_level": risk_level.value,
                    "anomaly_counts": anomaly_counts,
                    "total_anomalies": len(all_anomaly_events),
                }
                case_summaries.append(case_summary)
                all_results.append(case_summary)

            except Exception as e:
                console.print(f"[yellow]警告: 处理 {csv_path.name} 时出错: {e}[/yellow]")
            finally:
                progress.advance(task)

    # 汇总统计
    console.print("\n[bold magenta]批量分析汇总[/bold magenta]\n")

    # 高风险病例TOP10
    high_risk_cases = sorted(case_summaries, key=lambda x: x["risk_score"], reverse=True)[:10]
    if high_risk_cases:
        console.print("[bold yellow]高风险病例 TOP 10[/bold yellow]")
        hr_table = Table(show_header=True, header_style="bold magenta")
        hr_table.add_column("排名", style="cyan", width=4)
        hr_table.add_column("病例", style="cyan")
        hr_table.add_column("手术类型", style="yellow")
        hr_table.add_column("风险评分", style="red", width=10)
        hr_table.add_column("风险等级", style="red", width=8)
        for i, case in enumerate(high_risk_cases, 1):
            hr_table.add_row(
                str(i),
                case["file"],
                case["surgery_type"],
                f"{case['risk_score']:.1f}",
                case["risk_level"].upper(),
            )
        console.print(hr_table)
        console.print()

    # 各指标异常频率
    total_anomalies = sum(c["total_anomalies"] for c in case_summaries)
    freq_table = Table(title=f"各指标异常频率（共 {total_anomalies} 个异常事件）", show_header=True, header_style="bold magenta")
    freq_table.add_column("异常类型", style="cyan")
    freq_table.add_column("次数", style="yellow")
    freq_table.add_column("占比", style="dim")

    type_totals = {"slope_change": 0, "oscillation": 0, "sudden_drop": 0, "drift": 0}
    for case in case_summaries:
        for k, v in case["anomaly_counts"].items():
            type_totals[k] += v

    type_names = [
        ("slope_change", "先快后慢型"),
        ("oscillation", "振荡型"),
        ("sudden_drop", "骤降型"),
        ("drift", "漂移型"),
    ]
    for key, name in type_names:
        count = type_totals[key]
        if total_anomalies > 0:
            pct = count / total_anomalies * 100
            freq_table.add_row(name, str(count), f"{pct:.1f}%")
        else:
            freq_table.add_row(name, "0", "0%")
    console.print(freq_table)

    # 输出JSON
    if output_json:
        import json
        output_data = {
            "summary": {
                "total_cases": len(case_summaries),
                "total_anomalies": total_anomalies,
                "anomaly_type_totals": type_totals,
            },
            "cases": case_summaries,
            "high_risk_top10": high_risk_cases,
        }
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        console.print(f"\n[green]结果已保存到: {output_json}[/green]")


@main.command("narrate")
@click.option(
    "--input",
    "-i",
    "input_path",
    type=click.Path(exists=True),
    required=True,
    help="CSV文件路径或分析结果JSON路径",
)
@click.option(
    "--mock",
    "-m",
    is_flag=True,
    default=True,
    help="使用Mock叙事器（默认开启）",
)
@click.option(
    "--llm-api-key",
    "-k",
    type=str,
    default=None,
    help="LLM API密钥（如不提供则使用Mock）",
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    default=False,
    help="输出详细信息",
)
def narrate(input_path: str, mock: bool, llm_api_key: str, verbose: bool):
    """读取分析结果，用叙事层将异常事件转译为麻醉科听得懂的叙事文本

    支持--mock（默认）和--llm-api-key（真实API）两种模式。

    示例:
        python -m src.cli narrate --input data/case001.csv
        python -m src.cli narrate -i data/case001.csv --verbose
        python -m src.cli narrate -i data/case001.csv -k your_api_key_here
    """
    console.print(f"\n[bold cyan]术中风险时序预警系统 - 风险叙事[/bold cyan]")
    console.print(f"[dim]输入文件: {input_path} | Mock模式: {mock}[/dim]\n")

    # 创建叙事器
    narrator = create_narrator(mock=mock, api_key=llm_api_key, verbose=verbose)

    # 判断输入文件类型
    import json
    if input_path.endswith(".json"):
        # JSON格式：直接读取分析结果
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 解析异常事件
        events = []
        for item in data.get("cases", []):
            for anomaly_type_str, count in item.get("anomaly_counts", {}).items():
                if count > 0:
                    try:
                        at = AnomalyType(anomaly_type_str)
                        vt = VitalType.HEART_RATE  # 从case中推断
                        event = AnomalyEvent(
                            start_time=datetime.now(),
                            end_time=datetime.now(),
                            anomaly_type=at,
                            vital_type=vt,
                            severity_score=5.0,
                            description=f"{anomaly_type_str}异常",
                            details={"count": count},
                        )
                        events.append(event)
                    except ValueError:
                        pass

        # 生成叙事报告
        report = narrator.describe_anomalies(events)
        console.print(report)
    else:
        # CSV格式：需要先分析再叙事
        # 读取CSV
        vital_signs = []
        with open(input_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                vs = VitalSign(
                    timestamp=datetime.fromisoformat(row["timestamp"]),
                    heart_rate=float(row["heart_rate"]),
                    blood_pressure_systolic=float(row["blood_pressure_systolic"]),
                    blood_pressure_diastolic=float(row["blood_pressure_diastolic"]),
                    oxygen_saturation=float(row["oxygen_saturation"]),
                    temperature=float(row["temperature"]),
                )
                vital_signs.append(vs)

        if not vital_signs:
            console.print("[bold red]错误: CSV文件为空或格式错误[/bold red]")
            return

        # 分析异常
        from src.baseline_builder import BaselineBuilder
        from src.ewma_engine import EWMAEngine, EWMAConfig
        from src.morphology_detector import classify_anomaly

        baseline_size = min(30, len(vital_signs) // 3)
        preop_signals = vital_signs[:baseline_size]
        intraop_signals = vital_signs[baseline_size:]

        ewma_config = EWMAConfig(lambda_decay=0.3, sigma_multiplier=3.0)
        baseline_builder = BaselineBuilder()
        baseline_limits = baseline_builder.get_personalized_limits(preop_signals, ewma_config)

        # 检测异常
        all_anomaly_events = []
        for vital_type in VitalType:
            intraop_values = np.array([vs.get_value(vital_type) for vs in intraop_signals])

            # EWMA检测
            ewma_engine = EWMAEngine(ewma_config)
            ewma_result = ewma_engine.compute_ewma(
                intraop_values,
                [vs.timestamp.isoformat() for vs in intraop_signals],
            )
            breaches = ewma_engine.detect_breaches(ewma_result)

            # 形态检测
            morphology_results = classify_anomaly(vital_type, intraop_values)

            for morph_result in morphology_results:
                from src.models import AnomalyEvent
                event = AnomalyEvent(
                    start_time=intraop_signals[0].timestamp,
                    end_time=intraop_signals[-1].timestamp,
                    anomaly_type=morph_result.anomaly_type,
                    vital_type=vital_type,
                    severity_score=morph_result.severity_score,
                    description=f"{vital_type.value} {morph_result.anomaly_type.value}",
                    details=morph_result.details,
                )
                all_anomaly_events.append(event)

        # 生成叙事报告
        report = narrator.describe_anomalies(all_anomaly_events)
        console.print("\n" + report)


@main.command("run-pipeline")
@click.option(
    "--cases",
    "-n",
    type=int,
    default=5,
    help="生成病例数量（默认: 5）",
)
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(),
    default=None,
    help="输出目录路径（默认: data/pipeline_run/）",
)
@click.option(
    "--seed",
    "-s",
    type=int,
    default=42,
    help="随机种子（默认: 42）",
)
@click.option(
    "--mock",
    "-m",
    is_flag=True,
    default=True,
    help="使用Mock叙事器（默认开启）",
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    default=False,
    help="输出详细信息",
)
@click.option(
    "--ewma-lambda",
    "-l",
    "ewma_lambda",
    type=float,
    default=0.3,
    help="EWMA衰减参数（默认: 0.3）",
)
@click.option(
    "--baseline-minutes",
    "-b",
    type=int,
    default=30,
    help="术前窗口分钟数（默认: 30）",
)
def run_pipeline(cases: int, output_dir: str, seed: int, mock: bool, verbose: bool, ewma_lambda: float, baseline_minutes: int):
    """一键执行完整流水线：数据生成 → 分析 → 叙事

    整合generate/analyze/narrate三个子命令为一条CLI命令，
    方便快速演示和端到端测试。

    示例:
        python -m src.cli run-pipeline --cases 5 --seed 42
        python -m src.cli run-pipeline -n 3 -o data/my_run/ -s 123 --verbose
    """
    # 确定输出目录
    if output_dir is None:
        output_dir = "data/pipeline_run"
    else:
        output_dir = str(output_dir)

    console.print(f"\n[bold cyan]术中风险时序预警系统 - 完整流水线[/bold cyan]")
    console.print(f"[dim]病例数: {cases} | 输出目录: {output_dir} | 随机种子: {seed} | Mock模式: {mock}[/dim]\n")

    # Step 1: 生成数据
    console.print("[bold magenta]>>> 步骤1/3: 生成模拟数据[/bold magenta]")

    # 直接调用generate_batch，不通过click命令调用
    os.makedirs(output_dir, exist_ok=True)
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")

    console.print(f"[dim]病例数: {cases} | 输出目录: {output_dir} | 随机种子: {seed}[/dim]\n")

    stats = {
        "total": cases,
        "normal": 0,
        "slope_change": 0,
        "oscillation": 0,
        "sudden_drop": 0,
        "drift": 0,
        "combined": 0,
    }

    csv_files = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        main_task = progress.add_task("[cyan]生成病例数据...", total=cases)

        generated_files = generate_batch(
            n_cases=cases,
            output_dir=output_dir,
            seed=seed,
            duration_minutes=120,
        )
        csv_files = generated_files

        # 读取生成的CSV统计异常情况
        for csv_path in generated_files:
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    anomaly_type = row.get("anomaly_type", "")
                    if anomaly_type == "slope_change":
                        stats["slope_change"] += 1
                    elif anomaly_type == "oscillation":
                        stats["oscillation"] += 1
                    elif anomaly_type == "sudden_drop":
                        stats["sudden_drop"] += 1
                    elif anomaly_type == "drift":
                        stats["drift"] += 1
                    elif anomaly_type == "combined":
                        stats["combined"] += 1
                    else:
                        stats["normal"] += 1
                    break  # 每个文件只读一次

            progress.update(main_task, advance=1)

    console.print(f"\n[bold green]数据生成完成![/bold green]")
    console.print(f"[dim]总病例数: {stats['total']} | 正常: {stats['normal']} | 异常: {stats['total'] - stats['normal']}[/dim]\n")

    if not csv_files:
        console.print("[bold red]错误: 数据生成失败，未找到CSV文件[/bold red]")
        return

    console.print(f"[green]找到 {len(csv_files)} 个生成的CSV文件[/green]\n")

    # Step 2 & 3: 对每个病例执行分析和叙事
    all_reports = []
    high_risk_count = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("[cyan]分析和叙事中...", total=len(csv_files))

        for csv_file in csv_files:
            csv_path = Path(csv_file) if isinstance(csv_file, str) else csv_file
            console.print(f"\n[bold yellow]--- 处理病例: {csv_path.name} ---[/bold yellow]")

            # Step 2: 分析
            console.print("[bold cyan]>>> 步骤2/3: 分析病例数据[/bold cyan]")
            try:
                all_anomaly_events, analysis_results, max_risk = _analyze_csv_file(
                    input_path=str(csv_path),
                    baseline_minutes=baseline_minutes,
                    ewma_lambda=ewma_lambda
                )

                # 输出异常事件表格
                if all_anomaly_events:
                    event_table = Table(show_header=True, header_style="bold magenta")
                    event_table.add_column("时间", style="cyan", width=20)
                    event_table.add_column("指标", style="yellow")
                    event_table.add_column("类型", style="green")
                    event_table.add_column("严重度", style="red", width=8)
                    for event in sorted(all_anomaly_events, key=lambda e: e.start_time):
                        event_table.add_row(
                            event.start_time.strftime("%H:%M:%S"),
                            event.vital_type.value,
                            event.anomaly_type.value,
                            f"{event.severity_score:.1f}",
                        )
                    console.print(event_table)
                else:
                    console.print("[green]未检测到异常事件[/green]")

                # 输出摘要
                if analysis_results:
                    summary_table = Table(show_header=True, header_style="bold magenta")
                    summary_table.add_column("指标", style="cyan")
                    summary_table.add_column("EWMA评分", style="red", width=10)
                    summary_table.add_column("形态评分", style="red", width=10)
                    summary_table.add_column("综合评分", style="red", width=10)
                    for result in analysis_results:
                        vt = result["vital_type"]
                        summary_table.add_row(
                            vt.value,
                            f"{result['ewma_score']:.1f}",
                            f"{result['morph_score']:.1f}",
                            f"{result['combined_score']:.1f}",
                        )
                    console.print(summary_table)

                # 风险等级
                risk_scorer = RiskScorer()
                risk_level = risk_scorer.get_risk_level(max_risk)
                console.print(f"\n[bold]总体风险等级: {risk_level.value.upper()}[/bold]")
                console.print(f"[dim]最高综合评分: {max_risk:.1f}/100[/dim]\n")

                # 更新高风险计数
                if risk_level.value in ("high", "critical"):
                    high_risk_count += 1
            except Exception as e:
                import traceback
                console.print(f"[yellow]警告: 分析 {csv_path.name} 时出错: {e}[/yellow]")
                console.print(f"[dim]{traceback.format_exc()}[/dim]")

            # Step 3: 叙事
            console.print("[bold cyan]>>> 步骤3/3: 生成风险叙事[/bold cyan]")
            try:
                report = _narrate_csv_file(
                    input_path=str(csv_path),
                    mock=mock,
                    llm_api_key=None,
                    verbose=verbose
                )
                console.print("\n" + report)
            except Exception as e:
                import traceback
                console.print(f"[yellow]警告: 叙事生成 {csv_path.name} 时出错: {e}[/yellow]")
                console.print(f"[dim]{traceback.format_exc()}[/dim]")

            progress.update(task, advance=1)

    # 汇总输出
    console.print("\n" + "=" * 60)
    console.print("[bold magenta]流水线执行完成 - 汇总报告[/bold magenta]")
    console.print("=" * 60)
    console.print(f"[cyan]总病例数:[/cyan] {cases}")
    console.print(f"[cyan]输出目录:[/cyan] {os.path.abspath(output_dir)}")
    console.print(f"[cyan]高风险病例:[/cyan] {high_risk_count}")
    console.print(f"[cyan]中低风险病例:[/cyan] {cases - high_risk_count}")
    console.print(f"[dim]CSV文件位置: {os.path.abspath(output_dir)}[/dim]")

    # 列出生成的文件
    all_files = list(Path(output_dir).glob("*"))
    if all_files:
        file_table = Table(title="生成的文件列表", show_header=True, header_style="bold magenta")
        file_table.add_column("文件名", style="cyan")
        file_table.add_column("类型", style="yellow")
        for f in sorted(all_files):
            ext = f.suffix.upper()
            if ext == ".CSV":
                ftype = "数据"
            elif ext == ".JSON":
                ftype = "JSON"
            elif ext == ".HTML":
                ftype = "HTML"
            else:
                ftype = "其他"
            file_table.add_row(f.name, ftype)
        console.print(file_table)


@main.command("visualize")
@click.option(
    "--input",
    "-i",
    "input_path",
    type=click.Path(exists=True),
    required=True,
    help="CSV文件路径或批量分析JSON路径",
)
@click.option(
    "--type",
    "-t",
    "viz_type",
    type=click.Choice(["patient", "batch"]),
    default="patient",
    help="可视化类型: patient=单病人时间轴, batch=批量病例看板",
)
@click.option(
    "--output",
    "-o",
    "output_path",
    type=click.Path(),
    default=None,
    help="HTML输出路径（默认: 自动生成）",
)
@click.option(
    "--baseline-minutes",
    "-b",
    type=int,
    default=30,
    help="术前窗口分钟数（默认: 30）",
)
@click.option(
    "--ewma-lambda",
    "-l",
    "ewma_lambda",
    type=float,
    default=0.3,
    help="EWMA衰减参数（默认: 0.3）",
)
def visualize(input_path: str, viz_type: str, output_path: str, baseline_minutes: int, ewma_lambda: float):
    """读取CSV或分析结果，渲染HTML可视化

    支持单病人时间轴(patient)和批量病例看板(batch)两种模板。

    示例:
        python -m src.cli visualize --input data/case001.csv --type patient
        python -m src.cli visualize -i data/case001.csv -o output.html
        python -m src.cli visualize -i results.json --type batch -o dashboard.html
    """
    console.print(f"\n[bold cyan]术中风险时序预警系统 - HTML可视化[/bold cyan]")
    console.print(f"[dim]输入文件: {input_path} | 类型: {viz_type}[/dim]\n")

    # 确定输出路径
    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if viz_type == "patient":
            base_name = Path(input_path).stem
            output_path = f"visualization_{base_name}_{timestamp}.html"
        else:
            output_path = f"batch_dashboard_{timestamp}.html"
    else:
        output_path = str(output_path)

    # 确保输出目录存在
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # 获取模板目录
    template_dir = Path(__file__).parent.parent / "templates"
    env = Environment(loader=FileSystemLoader(str(template_dir)))

    if viz_type == "patient":
        from src.models import AnomalyEvent
        _render_patient_timeline(
            input_path, output_path, baseline_minutes, ewma_lambda,
            template_dir, env, console
        )
    else:
        _render_batch_dashboard(
            input_path, output_path, template_dir, env, console
        )


def _render_patient_timeline(input_path: str, output_path: str,
                             baseline_minutes: int, ewma_lambda: float,
                             template_dir: Path, env, console: Console):
    """渲染单病人时间轴HTML"""
    from src.models import AnomalyEvent
    # 读取CSV
    vital_signs = []
    patient_meta = {}
    with open(input_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i == 0:
                patient_meta = {
                    "patient_id": row.get("patient_id", ""),
                    "surgery_type": row.get("surgery_type", ""),
                    "anesthesia_method": row.get("anesthesia_method", ""),
                    "bmi": float(row.get("bmi", 0) or 0),
                    "comorbidities": row.get("comorbidities", ""),
                }
            vs = VitalSign(
                timestamp=datetime.fromisoformat(row["timestamp"]),
                heart_rate=float(row["heart_rate"]),
                blood_pressure_systolic=float(row["blood_pressure_systolic"]),
                blood_pressure_diastolic=float(row["blood_pressure_diastolic"]),
                oxygen_saturation=float(row["oxygen_saturation"]),
                temperature=float(row["temperature"]),
            )
            vital_signs.append(vs)

    if not vital_signs:
        console.print("[bold red]错误: CSV文件为空或格式错误[/bold red]")
        return

    # 分割术前/术中数据
    baseline_size = min(baseline_minutes, len(vital_signs) // 3)
    preop_signals = vital_signs[:baseline_size]
    intraop_signals = vital_signs[baseline_size:]

    # 建立个体化基线
    baseline_builder = BaselineBuilder()
    ewma_config = EWMAConfig(lambda_decay=ewma_lambda, sigma_multiplier=3.0)
    baseline_limits = baseline_builder.get_personalized_limits(preop_signals, ewma_config)
    risk_scorer = RiskScorer()

    # 检测异常
    all_anomaly_events = []
    max_risk = 0.0

    for vital_type in VitalType:
        intraop_values = np.array([vs.get_value(vital_type) for vs in intraop_signals])

        # EWMA检测
        ewma_engine = EWMAEngine(ewma_config)
        ewma_result = ewma_engine.compute_ewma(
            intraop_values,
            [vs.timestamp.isoformat() for vs in intraop_signals],
        )
        breaches = ewma_engine.detect_breaches(ewma_result)

        # 形态检测
        morphology_results = classify_anomaly(vital_type, intraop_values)

        for morph_result in morphology_results:
            event = AnomalyEvent(
                start_time=intraop_signals[0].timestamp,
                end_time=intraop_signals[-1].timestamp,
                anomaly_type=morph_result.anomaly_type,
                vital_type=vital_type,
                severity_score=morph_result.severity_score,
                description=f"{vital_type.value} {morph_result.anomaly_type.value}",
                details=morph_result.details,
            )
            all_anomaly_events.append(event)

    # 计算综合评分和风险等级
    overall_scores = []
    for vital_type in VitalType:
        ewma_score = 0.0
        morph_score = 0.0
        for event in all_anomaly_events:
            if event.vital_type == vital_type:
                morph_score = max(morph_score, risk_scorer.compute_morphology_score([event]))
        combined = risk_scorer.aggregate_score({vital_type: ewma_score}, {vital_type: morph_score})
        overall_scores.append(combined)

    max_risk = max(overall_scores) if overall_scores else 0.0
    risk_level = risk_scorer.get_risk_level(max_risk)

    # 准备模板数据
    vital_signals_data = []
    for vs in vital_signs:
        vital_signals_data.append({
            "timestamp": vs.timestamp.isoformat(),
            "heart_rate": vs.heart_rate,
            "blood_pressure_systolic": vs.blood_pressure_systolic,
            "blood_pressure_diastolic": vs.blood_pressure_diastolic,
            "oxygen_saturation": vs.oxygen_saturation,
            "temperature": vs.temperature,
        })

    # 异常事件数据
    anomaly_events_data = []
    for event in all_anomaly_events:
        severity_level = "low"
        if event.severity_score >= 8:
            severity_level = "critical"
        elif event.severity_score >= 6:
            severity_level = "high"
        elif event.severity_score >= 4:
            severity_level = "medium"

        anomaly_events_data.append({
            "start_time": event.start_time.strftime("%H:%M:%S"),
            "vital_type": event.vital_type.value,
            "vital_type_cn": _get_vital_type_cn(event.vital_type),
            "anomaly_type": event.anomaly_type.value,
            "anomaly_type_cn": _get_anomaly_type_cn(event.anomaly_type),
            "severity_score": event.severity_score,
            "severity_level": severity_level,
            "severity_level_cn": _get_severity_level_cn(severity_level),
            "description": event.description,
            "details": event.details,
        })

    # EWMA控制限
    ewma_limits_data = {}
    for vital_type in VitalType:
        limit = baseline_limits.get(vital_type)
        if limit:
            ewma_limits_data[vital_type.value] = {
                "ucl": limit.ucl,
                "lcl": limit.lcl,
                "center_line": limit.center_line,
            }

    # 风险等级中文
    risk_level_cn_map = {"low": "低", "medium": "中", "high": "高", "critical": "危"}

    template = env.get_template("patient_timeline.html")
    html_content = template.render(
        patient_id=patient_meta.get("patient_id", "未知"),
        surgery_type=patient_meta.get("surgery_type", "未知"),
        anesthesia_method=patient_meta.get("anesthesia_method", "未知"),
        bmi=patient_meta.get("bmi", 0),
        comorbidities=patient_meta.get("comorbidities", ""),
        risk_level=risk_level.value,
        risk_level_cn=risk_level_cn_map.get(risk_level.value, risk_level.value),
        overall_score=max_risk,
        vital_signals=vital_signals_data,
        anomaly_events=anomaly_events_data,
        ewma_limits=ewma_limits_data,
    )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    console.print(f"[bold green]HTML可视化已生成: {output_path}[/bold green]")


def _render_batch_dashboard(input_path: str, output_path: str,
                           template_dir: Path, env, console: Console):
    """渲染批量病例看板HTML"""
    # 读取JSON分析结果
    if not input_path.endswith(".json"):
        console.print("[bold red]错误: 批量看板需要JSON文件，请先运行 batch-analyze --output-json[/bold red]")
        return

    with open(input_path, "r", encoding="utf-8") as f:
        batch_data = json.load(f)

    # 提取手术类型列表和麻醉方式列表
    surgery_types = sorted(set(c.get("surgery_type", "") for c in batch_data.get("cases", []) if c.get("surgery_type")))
    anesthesia_methods = sorted(set(c.get("anesthesia_method", "") for c in batch_data.get("cases", []) if c.get("anesthesia_method")))

    template = env.get_template("batch_dashboard.html")
    html_content = template.render(
        batch_stats=batch_data,
        surgery_types=surgery_types,
        anesthesia_methods=anesthesia_methods,
    )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    console.print(f"[bold green]批量看板HTML已生成: {output_path}[/bold green]")


def _get_vital_type_cn(vital_type: VitalType) -> str:
    """获取体征类型中文名"""
    mapping = {
        VitalType.HEART_RATE: "心率",
        VitalType.BLOOD_PRESSURE_SYSTOLIC: "收缩压",
        VitalType.BLOOD_PRESSURE_DIASTOLIC: "舒张压",
        VitalType.OXYGEN_SATURATION: "血氧饱和度",
        VitalType.TEMPERATURE: "体温",
    }
    return mapping.get(vital_type, vital_type.value)


def _get_anomaly_type_cn(anomaly_type: AnomalyType) -> str:
    """获取异常类型中文名"""
    mapping = {
        AnomalyType.NORMAL: "正常",
        AnomalyType.SLOPE_CHANGE: "先快后慢",
        AnomalyType.OSCILLATION: "振荡型",
        AnomalyType.SUDDEN_DROP: "骤降型",
        AnomalyType.DRIFT: "漂移型",
        AnomalyType.COMBINED: "组合异常",
    }
    return mapping.get(anomaly_type, anomaly_type.value)


def _get_severity_level_cn(level: str) -> str:
    """获取严重程度等级中文名"""
    mapping = {"low": "轻度", "medium": "中度", "high": "高度", "critical": "危重"}
    return mapping.get(level, level)


if __name__ == "__main__":
    main()

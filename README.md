# Surgical Risk Forecaster

术中风险时序预警系统

## 项目简介

采集模拟监护仪时序数据（心率、血压、血氧、体温），用EWMA控制图建立个体化基线，检测形态异常拐点（先快后慢、振荡、骤降、漂移），LLM将异常形态转译为麻醉科听得懂的叙事，输出风险升级时间轴供麻醉医生参考。

## 核心功能

- **模拟监护仪数据生成器**：支持正常基线生成和多种形态异常注入
- **EWMA分析引擎**：滑动窗口更新的指数加权移动平均控制图
- **形态异常检测器**：斜率变化、振荡频率、骤降、漂移四种异常检测
- **风险评分聚合器**：多指标加权综合风险评分
- **LLM叙事层**：将异常数据转译为临床叙事文本
- **HTML可视化**：单病人时间轴和批量病例看板

## 技术栈

- Python 3.10+
- NumPy, Pandas
- Rich (终端UI)
- Jinja2 (模板渲染)
- Chart.js (可视化)

## 安装

```bash
pip install -r requirements.txt
```

## 快速开始

```bash
# 生成模拟数据
python -m src.cli generate --cases 10 --output data/sample_cases/ --seed 42

# 分析单个病例
python -m src.cli analyze --input data/sample_cases/case_001.csv

# 批量分析
python -m src.cli batch-analyze --input-dir data/sample_cases/

# 叙事模式
python -m src.cli narrate --input data/sample_cases/case_001.csv --mock

# 完整流水线
python -m src.cli run-pipeline --cases 5 --output-dir data/output/
```

## 项目结构

```
surgical-risk-forecaster/
├── README.md
├── requirements.txt
├── config.yaml
├── .gitignore
├── buymeacoffee.png
├── data/                    # 数据目录
├── templates/                # HTML模板目录
└── src/
    ├── __init__.py
    ├── models.py             # 数据模型
    ├── data_generator.py     # 模拟数据生成
    ├── ewma_engine.py         # EWMA控制图
    ├── baseline_builder.py    # 个体化基线
    ├── morphology_detector.py # 形态异常检测
    ├── risk_scorer.py         # 风险评分
    ├── narrator.py            # LLM叙事层
    └── cli.py                 # 命令行接口
```

## 配置说明

详见 `config.yaml`，可配置EWMA参数、风险评分权重、数据生成参数等。

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |

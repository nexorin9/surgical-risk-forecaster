# Surgical Risk Forecaster

Intraoperative Risk Temporal Early Warning System

## Project Overview

Captures simulated monitor time-series data (heart rate, blood pressure, oxygen saturation, temperature), uses EWMA control charts to establish individualized baselines, detects morphological anomaly inflection points (fast-then-slow, oscillation, sudden drop, drift), and translates abnormal patterns into anesthesia-understandable narratives via LLM, outputting a risk escalation timeline for anesthesiologist reference.

## Core Features

- **Simulated Monitor Data Generator**: Supports normal baseline generation and multiple morphological anomaly injection
- **EWMA Analysis Engine**: Sliding-window updated exponentially weighted moving average control chart
- **Morphological Anomaly Detector**: Four anomaly detection types: slope change, oscillation frequency, sudden drop, drift
- **Risk Score Aggregator**: Multi-indicator weighted composite risk score
- **LLM Narrative Layer**: Translates anomalous data into clinical narrative text
- **HTML Visualization**: Single patient timeline and batch case dashboard

## Tech Stack

- Python 3.10+
- NumPy, Pandas
- Rich (Terminal UI)
- Jinja2 (Template Rendering)
- Chart.js (Visualization)

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```bash
# Generate simulated data
python -m src.cli generate --cases 10 --output data/sample_cases/ --seed 42

# Analyze single case
python -m src.cli analyze --input data/sample_cases/case_001.csv

# Batch analysis
python -m src.cli batch-analyze --input-dir data/sample_cases/

# Narrative mode
python -m src.cli narrate --input data/sample_cases/case_001.csv --mock

# Full pipeline
python -m src.cli run-pipeline --cases 5 --output-dir data/output/
```

## Project Structure

```
surgical-risk-forecaster/
├── README.md
├── requirements.txt
├── config.yaml
├── .gitignore
├── buymeacoffee.png
├── data/                    # Data directory
├── templates/                # HTML template directory
└── src/
    ├── __init__.py
    ├── models.py             # Data models
    ├── data_generator.py     # Simulated data generation
    ├── ewma_engine.py         # EWMA control chart
    ├── baseline_builder.py    # Individualized baseline
    ├── morphology_detector.py # Morphological anomaly detection
    ├── risk_scorer.py         # Risk scoring
    ├── narrator.py            # LLM narrative layer
    └── cli.py                 # Command-line interface
```

## Configuration

See `config.yaml` for configurable EWMA parameters, risk scoring weights, data generation parameters, etc.
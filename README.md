# School Analytics Repository

## Overview
This repository contains an InsightFace quantization pipeline for school CCTV analytics. It has been reorganized for maintainability, reproducibility, and MLOps compliance.

## Directory Structure
```
.
├─ src/                      # Source code packages
│   ├─ recognition/          # Embedding extraction utilities
│   └─ quantization/        # Calibration and quantization scripts
├─ scripts/                  # Helper scripts (download models, benchmarks)
├─ docs/                     # Documentation and reference materials
│   ├─ references/          # Swarna, SAI, and framework docs
│   └─ frameworks/          # Architecture and feasibility analyses
├─ data/                     # Sample dataset (committed) and placeholders
│   └─ sample_dataset/      # Small images for testing
├─ models/                   # FP32 models (tracked via Git LFS)
├─ quantized_models/         # INT8 models (tracked via Git LFS)
├─ reports/                  # Validation and benchmark reports
├─ tests/                    # Unit tests (future)
├─ .gitignore
├─ .gitattributes
├─ requirements.txt
├─ environment.yml
└─ README.md
```

## Setup
```bash
# Create a virtual environment
python -m venv venv
source venv/bin/activate   # on Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download FP32 models
python scripts/download_models.py
```

## Usage
- **Quantization**: `python scripts/quantize.py`
- **Embedding Extraction**: `python src/recognition/embeddings.py`
- **Benchmarking**: `python scripts/benchmark.py`

## License
MIT

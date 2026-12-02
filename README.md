# MedImage

Edge-deployable deep learning pipeline for retinal OCT image denoising, lesion detection, and diagnostic triage (`CNV`, `DME`, `DRUSEN`, `NORMAL`).

## What It Does

- **Three-Stage Pipeline**: Denoises OCT scans (`models/despeckler/`), localizes anomalies against healthy tissue baselines (`models/anomaly_detector/`, `src_cpp/`), and classifies extracted regions for triage (`models/classifier/`).
- **Offline Logging & Privacy**: Includes SQLite telemetry buffering (`SHARP`) and patient metadata de-identification utilities in `src_python/`.
- **ONNX Exports**: Pre-exported ONNX models in `exports/` for cross-platform and embedded deployment.

## Directory Layout

```text
medimage/
├── calibration_data/   # Calibration scans and reader
├── data_scripts/       # Dataset preparation and splitting scripts
├── docs/               # Embedded cross-compilation docs
├── experiments/        # Experiment configs and runner
├── export/             # ONNX export scripts
├── exports/            # Exported ONNX model weights
├── models/             # Despeckler, anomaly detector, and classifier models
├── scripts/            # CLI pipeline and calibration scripts
├── src_cpp/            # Optional C++ pybind11 engine
├── src_python/         # ROI logic, session handling, anonymizer, SQLite logger
└── tests/              # Automated test suite
```

## Quick Start

Requires Python 3.11+.

```bash
git clone git@github.com:wwwrryyy/medical-imaging.git
cd medical-imaging
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Run the pipeline on a sample scan:

```bash
python scripts/run_pipeline.py calibration_data/pathology/anon_path_DME_016.png --out report_overlay.png
```

Run tests or reproduce an experiment:

```bash
pytest tests/
python experiments/run.py experiments/configs/family_a_unet_n2n_seed42.yaml
python experiments/analyze.py --split test --metric macro_auroc
```

## Disclaimer

> [!IMPORTANT]
> Research prototype only. Not certified as a medical device (no FDA 510(k) or CE mark) and not intended for primary clinical diagnosis without qualified ophthalmologist oversight.

## License

[Apache 2.0](./LICENSE).

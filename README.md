# Intelligent Industrial Visual Inspection System

PyTorch + OpenCV + Streamlit project that classifies products as **Normal / Defective**, localises defects and
shows everything in a quality-control dashboard. Three detectors are implemented and compared:

| Model | Type | Trained on | Localisation |
|---|---|---|---|
| **ResNet18/50** (transfer learning) | supervised classifier | normal + defective images | Grad-CAM |
| **PatchCore** | unsupervised | **normal images only** | patch-distance anomaly map |
| **Conv. Autoencoder** | unsupervised | **normal images only** | reconstruction-error map |

## 1. Install
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Pretrained ImageNet weights are downloaded automatically by torchvision on first use (internet required).
A GPU is recommended but not required (use `--backbone resnet18` for PatchCore on CPU).

## 2. Dataset
**Real data (recommended): MVTec AD.** Download from https://www.mvtec.com/company/research/datasets/mvtec-ad
(free for non-commercial use; license acceptance required) and extract a category, e.g.
```
data/mvtec_ad/bottle/{train/good, test/<defect>, ground_truth/<defect>}
```
**Demo data:** `python dataset.py --generate-synthetic` creates two synthetic categories
(`synthetic_plate`, `synthetic_fabric`) in the same layout. The app labels every synthetic result as
*demonstration only* - those numbers say nothing about real-world performance.

### Leakage-free protocol
* PatchCore / Autoencoder use only `train/good`.
* The labelled `test/` folder is split per defect type into supervised-train 60 % / validation 20 % / **held-out test 20 %**.
* ResNet trains on supervised-train + `train/good`; validation = early stopping + threshold calibration;
  **all three models are evaluated on the same held-out test images** (`python dataset.py --check bottle` prints sizes).
* Note: because the test set is split, results are not directly comparable to published MVTec numbers
  (which use the full test set and unsupervised-only training).

## 3. Train + evaluate
```bash
# everything in one go
python pipeline.py --category bottle
# or step by step
python train_resnet.py --category bottle --arch resnet18 --epochs 15
python patchcore.py    --category bottle                     # --backbone resnet18 for speed
python autoencoder.py  --category bottle --epochs 60
python evaluation.py   --category bottle
```
Outputs: `models/*.pt` (weights / memory bank), `results/metrics_<cat>.json`, `comparison_<cat>.csv/.png`,
`roc_<cat>.png`, `report_<cat>.md`, `thresholds_<cat>.json`.

Metrics - image level: accuracy, precision, recall, F1, AUROC. Pixel level: AUROC, IoU, Dice, precision, recall.
Thresholds are tuned for F1 on the validation split only.

## 4. Run the app
```bash
streamlit run app.py
```
Pages: Dashboard Overview, Image Inspection (upload or held-out sample, heat-map, overlay, bounding boxes),
Model Comparison, Inspection History (CSV in `outputs/`).

## Layout
`config.py` settings/paths - `dataset.py` scanning, splits, synthetic generator - `preprocessing.py` validation/transforms -
`train_resnet.py` - `patchcore.py` - `autoencoder.py` - `anomaly_detection.py` unified detectors + calibration -
`evaluation.py` - `visualization.py` - `inspection.py` engine + history - `app.py` UI - `pipeline.py` one-shot runner.

## Known simplifications
PatchCore omits the paper's score re-weighting; Grad-CAM maps are coarse; the autoencoder is a baseline and typically
trails PatchCore on textured/complex objects. Different MVTec categories may need tuning (e.g. flips are used as
augmentation for ResNet, which is wrong for orientation-sensitive objects such as `transistor`).

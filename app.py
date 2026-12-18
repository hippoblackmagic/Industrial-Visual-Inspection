"""Streamlit front-end: Intelligent Industrial Visual Inspection System.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

import config as C
from anomaly_detection import MissingModelError, available_models, trained_categories
from dataset import DatasetNotFoundError, make_splits
from evaluation import metrics_to_dataframe
from inspection import InspectionEngine, clear_history, load_history, log_inspection
from preprocessing import UnsupportedImageError
from visualization import mask_outline, plot_metric_bars, plot_roc_curves, side_by_side_figure

st.set_page_config(page_title="Industrial Visual Inspection", page_icon="🏭", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
.kpi {background: linear-gradient(145deg,#1B232C,#222D38); border:1px solid #2C3947; border-left:5px solid var(--c,#F39C12);
      border-radius:10px; padding:16px 18px; margin-bottom:8px;}
.kpi .label {font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; color:#8FA1B3;}
.kpi .value {font-size:2rem; font-weight:700; color:#E6EDF3; line-height:1.2;}
.kpi .sub {font-size:.8rem; color:#8FA1B3;}
.verdict {border-radius:10px; padding:18px 22px; font-size:1.6rem; font-weight:700; margin-bottom:12px;}
.verdict.ok {background:#12301F; border:1px solid #2ECC71; color:#2ECC71;}
.verdict.bad {background:#3A1814; border:1px solid #E74C3C; color:#E74C3C;}
.header {font-size:1.9rem; font-weight:700; margin-bottom:0;}
.subheader {color:#8FA1B3; margin-bottom:1rem;}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def kpi(label: str, value, sub: str = "", color: str = "#F39C12") -> None:
    st.markdown(f'<div class="kpi" style="--c:{color}"><div class="label">{label}</div>'
                f'<div class="value">{value}</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def show_image(img, caption=None) -> None:
    try:
        st.image(img, caption=caption, use_container_width=True)
    except TypeError:                       # newer Streamlit versions replaced the argument
        st.image(img, caption=caption, width="stretch")


def show_df(df: pd.DataFrame) -> None:
    try:
        st.dataframe(df, use_container_width=True, hide_index=True)
    except TypeError:
        st.dataframe(df, width="stretch", hide_index=True)


def demo_banner(category: str) -> None:
    if C.is_synthetic(category):
        st.warning("**Demonstration data.** This category uses a small *synthetic* dataset. Results show that the "
                   "pipeline works and are **not** representative of real industrial performance. "
                   "Use MVTec AD for real benchmarks.")


@st.cache_resource(show_spinner="Loading models...")
def get_engine(category: str) -> InspectionEngine:
    return InspectionEngine(category)


def load_metrics(category: str):
    p = C.metrics_path(category)
    return json.loads(p.read_text()) if p.exists() else None


def pick_category(key: str):
    cats = trained_categories()
    if not cats:
        st.error("No trained models found. Train at least one model first (see README):\n\n"
                 "`python dataset.py --generate-synthetic` then `python pipeline.py --category synthetic_plate`")
        return None
    return st.selectbox("Product category", cats, key=key)


# -------------------------------------------------------------------- pages
def page_dashboard():
    st.markdown('<div class="header">Dashboard Overview</div><div class="subheader">Live quality-control KPIs from the inspection log</div>', unsafe_allow_html=True)
    hist = load_history()
    total = len(hist)
    defective = int((hist["prediction"] == "Defective").sum()) if total else 0
    normal = total - defective
    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi("Total inspected", total, "all models", "#3498DB")
    with c2: kpi("Normal products", normal, "passed inspection", "#2ECC71")
    with c3: kpi("Defective products", defective, "flagged for rejection", "#E74C3C")
    with c4: kpi("Defect rate", f"{100 * defective / total:.1f}%" if total else "-", "defective / inspected", "#F39C12")

    if total:
        l, r = st.columns(2)
        with l:
            st.subheader("Verdicts by model")
            by_model = hist.groupby(["model", "prediction"]).size().unstack(fill_value=0)
            palette = {"Defective": "#E74C3C", "Normal": "#2ECC71"}
            st.bar_chart(by_model, color=[palette[c] for c in by_model.columns])
        with r:
            st.subheader("Inspections over time")
            ts = pd.to_datetime(hist["timestamp"], errors="coerce").dt.floor("min")
            st.line_chart(hist.assign(t=ts).groupby("t").size())
    else:
        st.info("No inspections yet. Open **Image Inspection** to analyse a product image.")

    st.subheader("Model performance (held-out test split)")
    cats = [c for c in C.ALL_CATEGORIES if C.metrics_path(c).exists()]
    if not cats:
        st.info("No evaluation results found. Run `python evaluation.py --category <name>`.")
        return
    cat = st.selectbox("Category", cats, key="dash_cat")
    rep = load_metrics(cat)
    demo_banner(cat)
    show_df(metrics_to_dataframe(rep).round(3))


def page_inspection():
    st.markdown('<div class="header">Image Inspection</div><div class="subheader">Upload a product image and run automated defect detection</div>', unsafe_allow_html=True)
    cat = pick_category("insp_cat")
    if cat is None:
        return
    demo_banner(cat)
    engine = get_engine(cat)
    models = available_models(cat)
    c1, c2, c3 = st.columns([1, 1, 1])
    model = c1.selectbox("Detection model", models)
    sensitivity = c2.slider("Sensitivity", 0.5, 2.0, 1.0, 0.05, help="Scales the calibrated thresholds. >1 flags more.")
    alpha = c3.slider("Heat-map opacity", 0.1, 0.9, 0.5, 0.05)
    src = st.radio("Image source", ["Upload image", "Held-out test sample"], horizontal=True)

    pil, name, gt_mask = None, None, None
    if src == "Upload image":
        up = st.file_uploader("Product image", type=[e.strip(".") for e in C.ALLOWED_EXTENSIONS])
        if up is not None:
            name = up.name
            try:
                from preprocessing import load_image_safe
                pil = load_image_safe(up)
            except UnsupportedImageError as e:
                st.error(f"Unsupported image: {e}")
    else:
        try:
            test = make_splits(cat)["test"]
            labels = [f"{Path(s.path).parent.name}/{Path(s.path).name}" for s in test]
            i = st.selectbox("Test image", range(len(test)), format_func=lambda k: labels[k])
            from preprocessing import load_image_safe
            pil, name = load_image_safe(test[i].path), labels[i]
            if test[i].mask_path:
                gt_mask = Image.open(test[i].mask_path).convert("L")
        except DatasetNotFoundError as e:
            st.error(str(e))

    if pil is not None:
        st.image(pil, caption="Input preview", width=280)
        if st.button("Run inspection", type="primary"):
            try:
                with st.spinner("Inspecting..."):
                    res = engine.inspect(pil, model, name, sensitivity, alpha)
                log_inspection(res)
            except (MissingModelError, FileNotFoundError, RuntimeError) as e:
                st.error(str(e)); return
            cls = "bad" if res.is_defective else "ok"
            st.markdown(f'<div class="verdict {cls}">{"⚠ DEFECTIVE" if res.is_defective else "✔ NORMAL"}'
                        f' &nbsp;<span style="font-size:1rem;font-weight:400">({res.model})</span></div>', unsafe_allow_html=True)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Anomaly / defect score", f"{res.score:.4f}")
            m2.metric("Decision threshold", f"{res.threshold:.4f}")
            m3.metric("Confidence" + (" (heuristic)" if res.model != "ResNet" else ""), f"{100 * res.confidence:.1f}%")
            m4.metric("Suspicious regions", len(res.regions), f"{res.elapsed_ms:.0f} ms")
            cols = st.columns(4)
            for col, (t, im) in zip(cols, [("Original", res.original), ("Anomaly heat-map", res.heatmap),
                                           ("Overlay", res.overlay), ("Detected regions", res.boxed)]):
                with col:
                    show_image(im, t)
            if gt_mask is not None:
                import numpy as np, cv2
                gm = cv2.resize(np.asarray(gt_mask), (res.original.shape[1], res.original.shape[0]), interpolation=cv2.INTER_NEAREST)
                show_image(mask_outline(res.original, gm), "Ground-truth defect outline (cyan) - for comparison")
            if res.regions:
                st.subheader("Region details")
                show_df(pd.DataFrame(res.regions).rename(columns={"area_pct": "area %", "peak": "peak score (0-1)"}).round(3))
            if res.model != "ResNet":
                st.caption("Confidence is a heuristic logistic mapping of the score distance to the threshold.")
            else:
                st.caption("ResNet localisation uses Grad-CAM - coarser than PatchCore/Autoencoder maps.")


def page_comparison():
    st.markdown('<div class="header">Model Comparison</div><div class="subheader">ResNet vs PatchCore vs Autoencoder on identical held-out test images</div>', unsafe_allow_html=True)
    cats = [c for c in C.ALL_CATEGORIES if C.metrics_path(c).exists()]
    if not cats:
        st.info("No evaluation results yet. Run `python evaluation.py --category <name>` after training.")
        return
    cat = st.selectbox("Category", cats)
    rep = load_metrics(cat)
    demo_banner(cat)
    st.caption(f"Test images: {rep['n_test']} ({rep['n_test_defective']} defective) | validation images used for thresholds: {rep['n_val']}")
    df = metrics_to_dataframe(rep)
    show_df(df.round(3))
    l, r = st.columns([3, 2])
    with l: st.pyplot(plot_metric_bars(df))
    with r: st.pyplot(plot_roc_curves(rep))
    rep_path = C.RESULTS_DIR / f"report_{cat}.md"
    if rep_path.exists():
        st.download_button("Download comparison report (.md)", rep_path.read_text(), file_name=rep_path.name)


def page_history():
    st.markdown('<div class="header">Inspection History</div><div class="subheader">Every inspection run in this installation</div>', unsafe_allow_html=True)
    hist = load_history()
    if hist.empty:
        st.info("No inspections recorded yet.")
        return
    f1, f2 = st.columns(2)
    verdict = f1.multiselect("Prediction", ["Normal", "Defective"], default=["Normal", "Defective"])
    models = f2.multiselect("Model", sorted(hist["model"].unique()), default=sorted(hist["model"].unique()))
    view = hist[hist["prediction"].isin(verdict) & hist["model"].isin(models)].sort_values("timestamp", ascending=False)
    show_df(view.drop(columns=["result_image"]))
    st.download_button("Download CSV", view.to_csv(index=False), "inspection_history.csv", "text/csv")
    sel = st.selectbox("View saved result image", ["-"] + view["result_image"].tolist())
    if sel != "-" and (C.OUTPUTS_DIR / sel).exists():
        show_image(str(C.OUTPUTS_DIR / sel), "Original | Overlay | Detected regions")
    if st.button("Clear history"):
        clear_history(); st.rerun()


# --------------------------------------------------------------------- main
st.sidebar.markdown("## 🏭 Visual Inspection")
st.sidebar.caption("AI-powered industrial quality control")
page = st.sidebar.radio("Navigation", ["Dashboard Overview", "Image Inspection", "Model Comparison", "Inspection History"])
st.sidebar.divider()
st.sidebar.caption(f"Device: **{C.DEVICE}**")
{"Dashboard Overview": page_dashboard, "Image Inspection": page_inspection,
 "Model Comparison": page_comparison, "Inspection History": page_history}[page]()

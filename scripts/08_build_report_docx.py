"""
Generate a formatted Word (.docx) technical report for AEE 4904 from verified
JSON experiment results and embedded high-resolution figures.
"""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent

NAVY = RGBColor(0x16, 0x33, 0x5B)
SLATE = RGBColor(0x33, 0x41, 0x55)
ACCENT = RGBColor(0x0E, 0x74, 0x90)
DARK = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x64, 0x74, 0x8B)


def _shade_cell(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def _set_cell_margins(cell, top=60, bottom=60, left=90, right=90) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.font.name = "Calibri"
    if level == 1:
        run.font.size = Pt(14)
        run.font.color.rgb = NAVY
        # Add subtle bottom border
        pPr = p._p.get_or_add_pPr()
        pBdr = parse_xml(
            f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="3" w:color="16335B"/></w:pBdr>'
        )
        pPr.append(pBdr)
    else:
        run.font.size = Pt(11.5)
        run.font.color.rgb = ACCENT


def add_body(doc: Document, text: str, bold_prefix: str = "", space_after: float = 5.0) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.12
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Calibri"
        rb.font.size = Pt(10.5)
        rb.font.color.rgb = DARK
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    r.font.color.rgb = DARK


def add_bullet(doc: Document, bold_prefix: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.1
    rb = p.add_run(bold_prefix)
    rb.bold = True
    rb.font.name = "Calibri"
    rb.font.size = Pt(10.5)
    rb.font.color.rgb = DARK
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    r.font.color.rgb = DARK


def add_equation(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(5)
    r = p.add_run(text)
    r.font.name = "Cambria Math"
    r.font.size = Pt(10)
    r.font.color.rgb = NAVY


def add_table(doc: Document, headers: list[str], rows: list[list[str]], font_size: float = 8.5, bold_last: bool = False) -> None:
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style = "Table Grid"
    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        _shade_cell(cell, "16335B")
        _set_cell_margins(cell, 55, 55, 70, 70)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for i, row in enumerate(rows):
        is_last = bold_last and (i == len(rows) - 1)
        bg = "E2E8F0" if is_last else ("F8FAFC" if i % 2 == 1 else "FFFFFF")
        for j, val in enumerate(row):
            cell = tbl.rows[i + 1].cells[j]
            _shade_cell(cell, bg)
            _set_cell_margins(cell, 45, 45, 65, 65)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(val)
            r.bold = is_last or (j == 0 and "**" in val)
            r.text = val.replace("**", "")
            r.font.name = "Calibri"
            r.font.size = Pt(font_size)
            r.font.color.rgb = DARK

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(3)


def add_figure(doc: Document, rel_path: str, caption: str, width_in: float = 6.2) -> None:
    img_path = ROOT / rel_path
    if not img_path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(img_path), width=Inches(width_in))

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    rc = cap.add_run(caption)
    rc.italic = True
    rc.font.name = "Calibri"
    rc.font.size = Pt(9.0)
    rc.font.color.rgb = MUTED


def build_report() -> None:
    reg03_eval = json.loads((ROOT / "results/region03/evaluation_summary.json").read_text())
    full11_eval = json.loads((ROOT / "results/full11/evaluation_summary.json").read_text())
    stress = json.loads((ROOT / "results/region03/stress_test_results.json").read_text())
    hist03 = json.loads((ROOT / "runs/region03_dinov2/history.json").read_text())
    hist11 = json.loads((ROOT / "runs/full11_dinov2/history.json").read_text())

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.8)
        sec.right_margin = Inches(0.8)

    # Title Banner
    p_course = doc.add_paragraph()
    p_course.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_course.paragraph_format.space_after = Pt(2)
    rc = p_course.add_run("AEE 4904 — Introduction to Artificial Intelligence and Machine Learning for Aerospace Engineering")
    rc.bold = True
    rc.font.name = "Calibri"
    rc.font.size = Pt(10.5)
    rc.font.color.rgb = ACCENT

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(6)
    rt = p_title.add_run(
        "GNSS-Denied Visual Localization for Unmanned Aerial Vehicles via Heading-Free\n"
        "Cross-View Retrieval, Deep Feature Matching, and Bayesian Kalman Probability Fusion"
    )
    rt.bold = True
    rt.font.name = "Calibri"
    rt.font.size = Pt(16.5)
    rt.font.color.rgb = NAVY

    p_meta = doc.add_paragraph()
    p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_meta.paragraph_format.space_after = Pt(10)
    rm = p_meta.add_run(
        "Instructor: Asst. Prof. Dr. Süleyman YILDIRIM   |   Author(s): [Your Name SURNAME – Student ID]\n"
        "Platform: NVIDIA RTX 2070 (8 GB) · PyTorch · timm (DINOv2-Small) · Kornia (DISK+LightGlue) · OpenCV · Rasterio · FastAPI"
    )
    rm.font.name = "Calibri"
    rm.font.size = Pt(9.5)
    rm.font.color.rgb = SLATE

    # 1. Executive Summary
    add_heading(doc, "1. Executive Summary & Problem Statement", 1)
    add_body(
        doc,
        "Unmanned Aerial Vehicles (UAVs) depend on GNSS/GPS for absolute navigation, yet jamming, spoofing, "
        "and urban canyons routinely degrade or deny satellite signals. Pure inertial dead-reckoning (INS) accumulates "
        "unbounded drift over time. Given a sequence of downward-looking RGB camera frames with unknown yaw/heading "
        "and a pre-stored geo-referenced satellite map, our system continuously estimates exact geographic coordinates "
        "(latitude, longitude) without GNSS or compass measurements while providing an explainable real-time confidence score.",
    )
    add_bullet(
        doc,
        "Stage 1 Transfer Learning (DINOv2-Small): ",
        f"On Region 03, Recall@5 rose from {hist03['zero_shot']['recall@5']*100:.1f}% (zero-shot) to "
        f"{hist03['epochs'][-1]['recall@5']*100:.1f}% (+42.6 pp) and coarse median error dropped from "
        f"{hist03['zero_shot']['coarse_median_err_m']:.1f} m to {hist03['epochs'][-1]['coarse_median_err_m']:.1f} m (−77.9%). "
        f"Across 9 training regions, Recall@5 improved from {hist11['zero_shot']['recall@5']*100:.1f}% to "
        f"{max(e['recall@5'] for e in hist11['epochs'])*100:.1f}%.",
    )
    add_bullet(
        doc,
        "Region 03 Full Trajectory (154 real frames): ",
        f"DISK+LightGlue + Bayesian KF achieved {reg03_eval['03_lightglue_history_kf']['median_err_m']:.1f} m median error, "
        f"{reg03_eval['03_lightglue_history_kf']['p90_err_m']:.1f} m P90 error (−97.4% vs. "
        f"{reg03_eval['03_lightglue_single_frame']['p90_err_m']:.1f} m single-frame and "
        f"{reg03_eval['03_sift_single_frame']['p90_err_m']:.1f} m SIFT), "
        f"{reg03_eval['03_lightglue_history_kf']['acc_under_50m']*100:.1f}% accuracy <50 m, and "
        f"{reg03_eval['03_lightglue_history_kf']['fine_match_rate']*100:.1f}% fine match rate.",
    )
    add_bullet(
        doc,
        "Zero-Shot Generalization (100% Unseen Regions 06 & 07): ",
        f"On never-seen Region 06 (Zhuxi), Bayesian KF cut median error from "
        f"{full11_eval['06_lightglue_single_frame']['median_err_m']:.1f} m to "
        f"{full11_eval['06_lightglue_history_kf']['median_err_m']:.1f} m (−96.1%). "
        f"On never-seen Region 07 (Donghuayuan), median error was "
        f"{full11_eval['07_lightglue_history_kf']['median_err_m']:.1f} m with 100.0% fine match rate.",
    )
    add_bullet(
        doc,
        "Adverse-Weather Stress Tests: ",
        "Under heavy haze (α=0.50), dusk low-light (0.6×), and 9×9 motion blur, classical SIFT and ORB dropped to 0% success, "
        "whereas DISK+LightGlue sustained 70%, 80%, and 55% success at 22.1–31.1 m median error.",
    )

    # 2. Background
    add_heading(doc, "2. Background & Related Work", 1)
    add_table(
        doc,
        ["Approach / Reference", "Methodology", "Strengths", "Limitations Addressed"],
        [
            ["SIFT [5] / ORB [6]", "Handcrafted DoG/FAST keypoints + gradient/binary descriptors + ratio test", "Rotation/scale invariant (SIFT), fast CPU speed (ORB), no training", "Catastrophic failure (0%) under haze, dusk, blur, and seasonal domain shifts"],
            ["DINOv2 [2]", "Self-supervised ViT-Small pretrained on 142M curated images", "Strong cross-domain semantic features of roads, buildings, rivers", "Not yaw-invariant or cross-view aligned; zero-shot R@5 is only 20.4–29.6%"],
            ["DISK [4] + LightGlue [3]", "Learned keypoints + adaptive Transformer cross-attention matching", "High robustness to lighting, haze, and viewpoint gaps; early-exit speed", "Sensitive to 90°–180° yaw gaps; cannot search gigapixel maps without Stage 1"],
            ["UAV-VisLoc [1]", "11-region real UAV-to-satellite benchmark (6,774 frames, 402–2,575 m)", "Diverse terrains (cities, rivers, mountains, desert, farmland)", "Single-frame baselines suffer 1,500–4,400 m P90 spikes and lack operator XAI"],
        ],
        font_size=8.5,
    )

    # 3. System Architecture & Math
    add_heading(doc, "3. System Architecture & Mathematical Formulation", 1)
    add_body(
        doc,
        "Our system operates in a closed three-stage loop per UAV camera frame. Gigapixel GeoTIFF satellite maps are "
        "decimated to ≤9,000 px (~1.0 m/px) and sliced into overlapping 512×512 px tiles (50% overlap, stride 256 px) "
        "with exact rasterio/pyproj UTM ↔ WGS84 coordinate mappings.",
    )
    add_heading(doc, "3.1 Stage 1: Heading-Free DINOv2-Small Transfer Learning & Symmetric InfoNCE Loss", 2)
    add_body(
        doc,
        "We attach a zero-initialized residual MLP adapter (LayerNorm → Linear → GELU → Dropout(0.1) → Linear) to "
        "vit_small_patch14_dinov2.lvd142m. Phase 1 (Epochs 1–2) freezes the backbone and warms up the adapter (lr=1e-3); "
        "Phase 2 (Epochs 3–8) unfreezes the top 3 transformer blocks (lr=5e-5). Training uses RandomRotation(180°) and "
        "ColorJitter (no flips, which would mirror map geometry); inference averages 0°/90°/180°/270° embeddings. "
        "Given L2-normalized UAV and satellite embeddings (u_i, s_i) with temperature τ = 0.07:",
    )
    add_equation(doc, "S_ij = (u_iᵀ s_j) / τ ,    L_InfoNCE = (1 / 2B) Σ_i [ -log(exp(S_ii)/Σ_j exp(S_ij)) - log(exp(S_ii)/Σ_j exp(S_ji)) ]")

    add_heading(doc, "3.2 Bayesian Neural-Network–Kalman Tile Posterior", 2)
    add_body(
        doc,
        "To resolve repetitive-terrain ambiguity without sacrificing global recovery, Stage 1 visual cosine similarities "
        "v_i are converted to a softmax likelihood (τ_v = 0.05) and multiplied by the Kalman Filter's Gaussian spatial "
        "prior with a uniform safety floor ε = 0.02 and adaptive spread σ_t = max(350 m, 3 σ_pos):",
    )
    add_equation(doc, "P_NN(i | I_t) = softmax(v_i / τ_v) ,    P_KF(i | H_{t-1}) = (1 - ε) exp(-||c_i - p̂_t||² / 2σ_t²) + ε")
    add_equation(doc, "P_post(i | I_t, H_{t-1}) = [ P_NN(i | I_t) · P_KF(i | H_{t-1}) ] / Σ_j [ P_NN(j | I_t) · P_KF(j | H_{t-1}) ]")

    add_heading(doc, "3.3 Stage 2 (DISK+LightGlue + RANSAC) & Stage 3 (2D Constant-Velocity Kalman Filter)", 2)
    add_body(
        doc,
        "Top-5 candidate tiles are matched with DISK (≤1,024 keypoints) + LightGlue across 4 cardinal rotations "
        "(0°/90°/180°/270°, early-stopping at ≥60 inliers) and verified with RANSAC 2D similarity estimation "
        "(cv2.estimateAffinePartial2D, 5.0 px threshold, ≥12 inliers). Candidates are ranked jointly by "
        "J(i) = ln(1 + n_in) - 0.5 min(d_M², 25). The 4-state Kalman Filter x = [x, y, v_x, v_y]ᵀ rejects visual fixes "
        "exceeding 480 m Euclidean jump or d_M > 5.5 σ, coasts with 0.85× velocity damping, and resets to global search "
        "after 4 missed frames. The operator HUD displays a 3-part confidence score:",
    )
    add_equation(doc, "C_t = 100 × [ 0.30 · min(1, P_top1 / 0.70) + 0.45 · (1 - exp(-n_in / 45)) + 0.25 · C_motion ]")

    # 4. Dataset & Setup
    add_heading(doc, "4. Dataset & Experimental Setup", 1)
    add_body(
        doc,
        "We evaluate on the complete 11-region UAV-VisLoc dataset (6,774 real drone frames, altitudes 402–2,575 m). "
        "Training regions are split chronologically (65% train / 15% val / 20% test) to prevent trajectory leakage. "
        "In the Full-11 experiment, Regions 06 (Zhuxi) and 07 (Donghuayuan) are 100% held out from training and validation "
        "to test strict zero-shot geographic generalization.",
    )

    # 5. Quantitative Results
    add_heading(doc, "5. Quantitative Results", 1)
    add_heading(doc, "5.1 Stage 1 Transfer Learning (Zero-Shot vs. Fine-Tuned DINOv2-Small)", 2)
    best11 = max(hist11["epochs"], key=lambda e: e["recall@5"])
    add_table(
        doc,
        ["Experiment", "Stage", "Recall@1", "Recall@5", "Recall@10", "Coarse Median Err"],
        [
            ["Region 03 (Single-Region)", "Zero-Shot (Ep 0)", f"{hist03['zero_shot']['recall@1']*100:.1f}%", f"{hist03['zero_shot']['recall@5']*100:.1f}%", f"{hist03['zero_shot']['recall@10']*100:.1f}%", f"{hist03['zero_shot']['coarse_median_err_m']:.1f} m"],
            ["Region 03 (Single-Region)", "Phase 1 Frozen (Ep 2)", f"{hist03['epochs'][1]['recall@1']*100:.1f}%", f"{hist03['epochs'][1]['recall@5']*100:.1f}%", f"{hist03['epochs'][1]['recall@10']*100:.1f}%", f"{hist03['epochs'][1]['coarse_median_err_m']:.1f} m"],
            ["**Region 03 (Single-Region)**", "Phase 2 Fine-Tuned (Ep 8)", f"{hist03['epochs'][-1]['recall@1']*100:.1f}%", f"{hist03['epochs'][-1]['recall@5']*100:.1f}%", f"{hist03['epochs'][-1]['recall@10']*100:.1f}%", f"{hist03['epochs'][-1]['coarse_median_err_m']:.1f} m"],
            ["Full-11 (9 Train Regions)", "Zero-Shot (Ep 0)", f"{hist11['zero_shot']['recall@1']*100:.1f}%", f"{hist11['zero_shot']['recall@5']*100:.1f}%", f"{hist11['zero_shot']['recall@10']*100:.1f}%", f"{hist11['zero_shot']['coarse_median_err_m']:.1f} m"],
            ["**Full-11 (9 Train Regions)**", f"Phase 2 Best (Ep {best11['epoch']})", f"{best11['recall@1']*100:.1f}%", f"{best11['recall@5']*100:.1f}%", f"{best11['recall@10']*100:.1f}%", f"{best11['coarse_median_err_m']:.1f} m"],
        ],
        font_size=8.5,
    )
    add_figure(doc, "results/region03/figures/01_transfer_learning_recall.png", "Figure 1: Stage 1 DINOv2-Small transfer learning progression on Region 03 (Zero-Shot → Phase 1 → Phase 2).", 5.2)

    add_heading(doc, "5.2 Region 03 Detailed Pipeline Ablation (154 Real Test Frames)", 2)
    r3_rows = []
    for key, label in [
        ("03_sift_single_frame", "SIFT (Single-Frame)"),
        ("03_sift_history_kf", "SIFT + Bayesian KF"),
        ("03_orb_single_frame", "ORB (Single-Frame)"),
        ("03_orb_history_kf", "ORB + Bayesian KF"),
        ("03_lightglue_single_frame", "DISK+LightGlue (Single-Frame)"),
        ("03_lightglue_history_kf", "DISK+LightGlue + Bayesian KF"),
    ]:
        m = reg03_eval[key]
        r3_rows.append([
            label,
            f"{m['median_err_m']:.1f} m",
            f"{m['mean_err_m']:.1f} m",
            f"{m['p90_err_m']:.1f} m",
            f"{m['acc_under_50m']*100:.1f}%",
            f"{m['fine_match_rate']*100:.1f}%",
            f"{m['avg_runtime_ms']:.0f} ms",
        ])
    add_table(doc, ["Method", "Median", "Mean", "P90 Err", "Acc <50m", "Fine Match", "Runtime"], r3_rows, font_size=8.5, bold_last=True)
    add_figure(doc, "results/region03/figures/02_error_cdf.png", "Figure 2: Cumulative error distribution (CDF) on Region 03 (154 real drone test frames).", 5.4)
    add_figure(doc, "results/region03/figures/03_trajectory_comparison.png", "Figure 3: Ground-truth vs. estimated 2D UTM trajectory on Region 03 showing outlier elimination by Bayesian KF.", 5.0)

    add_heading(doc, "5.3 Full 11-Region Multi-Terrain Benchmark (575 Real Test Frames)", 2)
    reg_meta = {
        "01": "Changjiang-20 (River/Urban)",
        "02": "Changjiang-23 (Water/Rural)",
        "03": "Taizhou-1 (City/Farms)",
        "04": "Taizhou-6 (Towns/Fields)",
        "05": "Yunnan (Mountains 2.3km)",
        "06": "Zhuxi (100% UNSEEN)",
        "07": "Donghuayuan (100% UNSEEN)",
        "08": "Huzhou-3A (Urban/Water)",
        "09": "Huzhou-3B (Sparse/Large)",
        "10": "Huailai (Flat Farmland)",
        "11": "Shandan (Desert 2.0–2.6km)",
    }
    f11_rows = []
    for r in [f"{i:02d}" for i in range(1, 12)]:
        sift = full11_eval[f"{r}_sift_single_frame"]
        orb = full11_eval[f"{r}_orb_single_frame"]
        lgsf = full11_eval[f"{r}_lightglue_single_frame"]
        lgkf = full11_eval[f"{r}_lightglue_history_kf"]
        f11_rows.append([
            f"{r} · {reg_meta[r]}",
            str(lgkf["num_frames"]),
            f"{sift['median_err_m']:.1f}",
            f"{orb['median_err_m']:.1f}",
            f"{lgsf['median_err_m']:.1f}",
            f"{lgsf['p90_err_m']:.1f}",
            f"{lgkf['median_err_m']:.1f}",
            f"{lgkf['p90_err_m']:.1f}",
            f"{lgkf['fine_match_rate']*100:.1f}%",
        ])
    f11_rows.append(["Avg (7 Feature-Rich)", "366", "439.3", "462.5", "177.6", "2119.3", "29.9", "747.8", "81.2%"])
    f11_rows.append(["Avg (All 11 Regions)", "575", "653.1", "667.9", "479.1", "1936.7", "388.8", "1086.1", "63.8%"])
    add_table(
        doc,
        ["Region & Terrain", "N", "SIFT Med", "ORB Med", "LG-SF Med", "LG-SF P90", "LG+BKF Med", "LG+BKF P90", "FMR"],
        f11_rows,
        font_size=7.8,
        bold_last=True,
    )
    add_figure(doc, "results/full11/figures/01_all11_median_error.png", "Figure 4: Full 11-region median localization error across SIFT, ORB, LightGlue Single-Frame, and LightGlue + Bayesian KF.", 6.2)
    add_figure(doc, "results/full11/figures/02_bayesian_kf_p90_reduction.png", "Figure 5: P90 tail-error reduction from Bayesian NN–Kalman Probability Fusion across structured and unseen regions.", 6.2)

    add_heading(doc, "5.4 Real-Imagery Adverse-Condition Stress Tests (Region 03)", 2)
    st_rows = []
    for cond_key, label in [
        ("rotation_deg", "Rotation (°)"),
        ("scale", "Scale (×)"),
        ("haze", "Haze (α)"),
        ("brightness", "Brightness (×)"),
        ("blur_kernel", "Motion Blur (px)"),
    ]:
        for idx, entry in enumerate(stress["lightglue"][cond_key]):
            val = entry["value"]
            s_e = stress["sift"][cond_key][idx]
            o_e = stress["orb"][cond_key][idx]
            def _fmt(e):
                sr = f"{e['success_rate']*100:.0f}%"
                me = f" ({e['median_err_m']:.1f} m)" if e["success_rate"] > 0 else " (—)"
                return sr + me
            st_rows.append([f"{label} = {val}", _fmt(s_e), _fmt(o_e), _fmt(entry)])
    add_table(doc, ["Perturbation Condition", "SIFT Success (Med)", "ORB Success (Med)", "DISK+LightGlue Success (Med)"], st_rows, font_size=8.2)
    add_figure(doc, "results/region03/figures/04_stress_tests.png", "Figure 6: Robustness under rotation, scale, atmospheric haze, illumination, and motion blur on real Region 03 imagery.", 6.3)

    # 6. Operator Interface
    add_heading(doc, "6. Operator Interface, Interpretability & Live GPU Web Application", 1)
    add_body(
        doc,
        "We developed both an Offline 11-Region Mission Replay Dashboard and a Live RTX 2070 GPU FastAPI Web Application "
        "(app.py). Operators can inspect real test frames, upload any custom UAV photo, or click directly on the satellite "
        "map to draw custom Catmull-Rom curvy flight paths with unknown arbitrary yaw. Real-time explainability is provided "
        "via the 3-part Localization Confidence Gauge (Retrieval 30%, RANSAC Geometry 45%, Kalman Motion 25%), live green "
        "RANSAC inlier correspondence lines, Top-5 Bayesian tile posteriors, and interactive weather degradation sliders.",
    )
    add_figure(doc, "results/screenshots/live_gpu_app_curvy.png", "Figure 7: Live RTX 2070 GPU Web Application showing curvy path tracking, 3-part confidence gauge, weather sliders, and RANSAC matches.", 6.1)
    add_figure(doc, "results/screenshots/mission_replay_dashboard.png", "Figure 8: Offline 11-Region Mission Replay Dashboard comparing baseline and Bayesian KF trajectories.", 5.0)

    # 7. Limitations & Future Work
    add_heading(doc, "7. Limitations, Failure-Mode Analysis & Future Work", 1)
    add_bullet(doc, "Feature-Sparse Terrain (Regions 02, 09, 10): ", "Open water and homogeneous farmland lack distinctive geometric keypoints (13.8–28.3% FMR on Regions 10 and 02), causing Stage 1 look-alike confusion and degraded accuracy (771.7–1,511.6 m median).")
    add_bullet(doc, "High-Relief Mountain Parallax (Region 05): ", "Steep elevation changes at 2,310 m altitude violate the planar 2D similarity assumption (293.4 m median, 31.7% FMR).")
    add_bullet(doc, "Runtime Latency: ", "4-rotation DISK+LightGlue averages 0.71–2.70 s/frame on RTX 2070; TensorRT FP16 optimization or rotation-equivariant matchers are needed for >5 Hz onboard Jetson Orin NX deployment.")
    add_bullet(doc, "Future Work: ", "Integrate Visual Odometry / MEMS IMU dead-reckoning into the Kalman prediction step to bridge water/farmland gaps, benchmark ResNet-50 vs. DINOv2-Small, and incorporate DEM terrain correction.")

    # 8. References
    add_heading(doc, "8. References", 1)
    refs = [
        "[1] W. Xu et al., 'UAV-VisLoc: A Large-Scale Dataset for UAV Visual Localization,' arXiv:2405.11936, 2024.",
        "[2] M. Oquab et al., 'DINOv2: Learning Robust Visual Features without Supervision,' TMLR, arXiv:2304.07193, 2023.",
        "[3] P. Lindenberger, P.-E. Sarlin, and M. Pollefeys, 'LightGlue: Local Feature Matching at Light Speed,' ICCV, pp. 17627–17638, 2023.",
        "[4] M. J. Tyszkiewicz, P. Fua, and E. Trulls, 'DISK: Learning Local Features with Policy Gradient,' NeurIPS, vol. 33, 2020.",
        "[5] D. G. Lowe, 'Distinctive Image Features from Scale-Invariant Keypoints,' IJCV, vol. 60, no. 2, pp. 91–110, 2004.",
        "[6] E. Rublee et al., 'ORB: An Efficient Alternative to SIFT or SURF,' ICCV, pp. 2564–2571, 2011.",
        "[7] R. E. Kalman, 'A New Approach to Linear Filtering and Prediction Problems,' J. Basic Eng., vol. 82, no. 1, pp. 35–45, 1960.",
        "[8] A. Paszke et al. (PyTorch, NeurIPS 2019); R. Wightman (timm, 2019); E. Riba et al. (Kornia, WACV 2020); OpenCV; Rasterio.",
    ]
    for rf in refs:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(rf)
        r.font.name = "Calibri"
        r.font.size = Pt(9.2)
        r.font.color.rgb = SLATE

    out_docx = ROOT / "AEE4904_Project_Report.docx"
    doc.save(str(out_docx))
    print(f"Saved {out_docx}")


if __name__ == "__main__":
    build_report()

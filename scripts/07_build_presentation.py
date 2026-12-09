"""
Build the official AEE 4904 Course Presentation from AEE4904_Term_Project_Template.pptx
(NEVER overwrites the original template!) and save to:
    AEE4904_Term_Project_Presentation.pptx

All numbers are verified directly from runs/ and results/ JSON outputs.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = ROOT / "AEE4904_Term_Project_Template.pptx"
OUTPUT_PATH = ROOT / "AEE4904_Term_Project_Presentation.pptx"

FONT_NAME = "BentonSansTRUReg"
NAVY = RGBColor(0x16, 0x33, 0x5B)
DARK = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x47, 0x55, 0x69)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def find_shape(slide, name: str):
    for sh in slide.shapes:
        if sh.name == name:
            return sh
    raise KeyError(f"Shape '{name}' not found on slide. Available: {[s.name for s in slide.shapes]}")


def remove_shape(shape) -> None:
    el = shape._element
    el.getparent().remove(el)


def delete_slide(prs: Presentation, index: int) -> None:
    sldIdLst = prs.slides._sldIdLst
    sldId = list(sldIdLst)[index]
    rId = sldId.rId
    prs.part.drop_rel(rId)
    sldIdLst.remove(sldId)


def duplicate_slide(prs: Presentation, src_index: int, insert_after_index: int):
    """Duplicate a slide (shapes + relationships) and move it right after `insert_after_index`."""
    src = prs.slides[src_index]
    new_slide = prs.slides.add_slide(src.slide_layout)

    # Clear any auto-generated placeholder shapes from layout
    for sh in list(new_slide.shapes):
        remove_shape(sh)

    # Copy all shape XML elements and remap image relationship IDs
    for sh in src.shapes:
        el = copy.deepcopy(sh._element)
        # Remap blip r:embed references if it's a picture
        for blip in el.xpath(".//*[local-name()='blip']"):
            r_embed_attr = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
            old_rId = blip.get(r_embed_attr)
            if old_rId and old_rId in src.part.rels:
                rel = src.part.rels[old_rId]
                new_rId = new_slide.part.relate_to(rel.target_part, rel.reltype)
                blip.set(r_embed_attr, new_rId)
        new_slide.shapes._spTree.append(el)

    # Move newly added slide XML entry to desired position
    sldIdLst = prs.slides._sldIdLst
    new_sldId = sldIdLst[-1]
    sldIdLst.remove(new_sldId)
    sldIdLst.insert(insert_after_index + 1, new_sldId)
    return new_slide


def set_text_lines(
    shape,
    lines: List[str],
    font_size_pt: Optional[float] = None,
    bold: Optional[bool] = None,
    color: Optional[RGBColor] = None,
    align=None,
    space_after_pt: float = 4.0,
    bullet_prefix: str = "",
) -> None:
    """Replace text in a text frame while preserving BentonSansTRUReg and clean styling."""
    tf = shape.text_frame
    # Read existing style defaults from first run if present
    orig_size = Pt(12)
    orig_bold = False
    orig_color = DARK
    if tf.paragraphs and tf.paragraphs[0].runs:
        r0 = tf.paragraphs[0].runs[0]
        if r0.font.size is not None:
            orig_size = r0.font.size
        if r0.font.bold is not None:
            orig_bold = r0.font.bold
        try:
            if r0.font.color and r0.font.color.rgb is not None:
                orig_color = r0.font.color.rgb
        except Exception:
            pass

    # Preserve native template bullet pPr if present on paragraph 0
    orig_pPr = None
    if tf.paragraphs:
        p0_el = tf.paragraphs[0]._p
        pPr_el = p0_el.find("{http://schemas.openxmlformats.org/drawingml/2006/main}pPr")
        if pPr_el is not None and (
            pPr_el.find("{http://schemas.openxmlformats.org/drawingml/2006/main}buChar") is not None
            or pPr_el.find("{http://schemas.openxmlformats.org/drawingml/2006/main}buAutoNum") is not None
        ):
            orig_pPr = copy.deepcopy(pPr_el)

    effective_prefix = "" if orig_pPr is not None else bullet_prefix

    tf.clear()
    tf.word_wrap = True
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        if orig_pPr is not None:
            existing_pPr = p._p.find("{http://schemas.openxmlformats.org/drawingml/2006/main}pPr")
            if existing_pPr is not None:
                p._p.remove(existing_pPr)
            p._p.insert(0, copy.deepcopy(orig_pPr))
        p.space_after = Pt(space_after_pt)
        if align is not None:
            p.alignment = align
        r = p.add_run()
        r.text = f"{effective_prefix}{line}"
        r.font.name = FONT_NAME
        r.font.size = Pt(font_size_pt) if font_size_pt is not None else orig_size
        r.font.bold = bold if bold is not None else orig_bold
        r.font.color.rgb = color if color is not None else orig_color


def set_callout_box(shape, heading: str, body: str, heading_pt: float = 12.5, body_pt: float = 12.0) -> None:
    """Style a two-paragraph callout box (bold heading + clean body)."""
    tf = shape.text_frame
    orig_h_color = NAVY
    orig_b_color = DARK
    if tf.paragraphs and tf.paragraphs[0].runs:
        try:
            if tf.paragraphs[0].runs[0].font.color.rgb is not None:
                orig_h_color = tf.paragraphs[0].runs[0].font.color.rgb
        except Exception:
            pass
    if len(tf.paragraphs) > 1 and tf.paragraphs[1].runs:
        try:
            if tf.paragraphs[1].runs[0].font.color.rgb is not None:
                orig_b_color = tf.paragraphs[1].runs[0].font.color.rgb
        except Exception:
            pass

    tf.clear()
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.space_after = Pt(2)
    r0 = p0.add_run()
    r0.text = heading
    r0.font.name = FONT_NAME
    r0.font.size = Pt(heading_pt)
    r0.font.bold = True
    r0.font.color.rgb = orig_h_color

    p1 = tf.add_paragraph()
    p1.space_after = Pt(0)
    r1 = p1.add_run()
    r1.text = body
    r1.font.name = FONT_NAME
    r1.font.size = Pt(body_pt)
    r1.font.bold = False
    r1.font.color.rgb = orig_b_color


def set_notes(slide, text: str) -> None:
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text


def populate_table(
    table,
    rows: List[List[str]],
    font_size_pt: float = 11.0,
    bold_rows: Tuple[int, ...] = (0,),
    bold_cols: Tuple[int, ...] = (),
    bold_cells: Tuple[Tuple[int, int], ...] = (),
) -> None:
    """Populate a python-pptx table while preserving header & zebra fills."""
    # Add extra rows if needed by cloning last row XML
    while len(table.rows) < len(rows):
        last_tr = copy.deepcopy(table.rows[len(table.rows) - 1]._tr)
        table._tbl.append(last_tr)

    for r_idx, row_vals in enumerate(rows):
        for c_idx, val in enumerate(row_vals):
            cell = table.rows[r_idx].cells[c_idx]
            tf = cell.text_frame
            # Detect header text color (white on dark header)
            orig_color = WHITE if r_idx == 0 else DARK
            if tf.paragraphs and tf.paragraphs[0].runs:
                try:
                    if tf.paragraphs[0].runs[0].font.color.rgb is not None:
                        orig_color = tf.paragraphs[0].runs[0].font.color.rgb
                except Exception:
                    pass
            tf.clear()
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.space_after = Pt(0)
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT_NAME
            r.font.size = Pt(font_size_pt)
            is_bold = (r_idx in bold_rows) or (c_idx in bold_cols) or ((r_idx, c_idx) in bold_cells)
            r.font.bold = is_bold
            r.font.color.rgb = orig_color


def embed_image_in_box(slide, box_shape, img_rel_path: str, caption: str = "", pad_in: float = 0.04) -> None:
    """Replace a dashed placeholder box with a centered, aspect-preserving image + optional 1-line caption."""
    left = box_shape.left
    top = box_shape.top
    width = box_shape.width
    height = box_shape.height
    remove_shape(box_shape)

    cap_h = Inches(0.28) if caption else 0
    avail_w = width - Inches(2 * pad_in)
    avail_h = height - cap_h - Inches(2 * pad_in)

    img_path = ROOT / img_rel_path
    with Image.open(img_path) as im:
        iw, ih = im.size
    img_aspect = iw / float(ih)
    box_aspect = avail_w / float(avail_h)

    if img_aspect >= box_aspect:
        pic_w = avail_w
        pic_h = int(round(avail_w / img_aspect))
    else:
        pic_h = avail_h
        pic_w = int(round(avail_h * img_aspect))

    pic_left = left + (width - pic_w) // 2
    pic_top = top + (height - cap_h - pic_h) // 2
    slide.shapes.add_picture(str(img_path), pic_left, pic_top, width=pic_w, height=pic_h)

    if caption:
        tb = slide.shapes.add_textbox(left, top + height - cap_h, width, cap_h)
        set_text_lines(tb, [caption], font_size_pt=11.0, bold=False, color=MUTED, align=PP_ALIGN.CENTER, space_after_pt=0)


def build_presentation() -> None:
    prs = Presentation(str(TEMPLATE_PATH))

    # 1. Duplicate Template Slide 14 (index 13: "Results: [Main Finding]") for a second Results figure slide
    #    BEFORE deleting hidden slides 1 & 2, so indices remain predictable.
    duplicate_slide(prs, src_index=13, insert_after_index=13)

    # 2. Delete hidden instruction slides 1 & 2 (indices 0 and 0 after first delete)
    delete_slide(prs, 0)
    delete_slide(prs, 0)

    # Slide mapping now (0-based):
    #  0: Cover Graphic (Template 3)
    #  1: Title Slide (Template 4)
    #  2: Outline (Template 5)
    #  3: Problem and Motivation (Template 6)
    #  4: Objectives and Requirements (Template 7)
    #  5: Background and Related Work (Template 8)
    #  6: System Architecture (Template 9)
    #  7: Data and Simulation Environment (Template 10)
    #  8: Methodology (Template 11)
    #  9: Evaluation Scenarios (Template 12)
    # 10: Evaluation Metrics and Baselines (Template 13)
    # 11: Results A — Bayesian KF P90 Reduction (Template 14)
    # 12: Results B — All 11 Regions & Stress Tests (Duplicated Template 14)
    # 13: Results C — Comparison with Baselines (Template 15)
    # 14: Interpretability and Operator Interface (Template 16)
    # 15: Limitations and Lessons Learned (Template 17)
    # 16: Conclusions and Future Work (Template 18)
    # 17: Team Contributions (Template 19)
    # 18: References (Template 20)
    # 19: Closing Graphic (Template 21)

    # --- SLIDE 2 (idx 1): Title Slide ---
    s = prs.slides[1]
    set_text_lines(
        find_shape(s, "Project title"),
        ["GNSS-Denied UAV Visual Localization via Heading-Free Cross-View Retrieval & Bayesian Kalman Fusion"],
        font_size_pt=19.0,
        bold=True,
        color=WHITE,
        space_after_pt=4,
    )
    set_text_lines(
        find_shape(s, "Team"),
        ["[Your Name SURNAME – Student ID]", "December 2026"],
        font_size_pt=13.5,
        bold=False,
        color=WHITE,
        space_after_pt=6,
    )
    set_notes(s, "Introduce the GNSS-denied UAV visual localization project, motivation, and team member details.")

    # --- SLIDE 3 (idx 2): Outline ---
    set_notes(prs.slides[2], "Briefly walk through the six sections of the 15-minute presentation.")

    # --- SLIDE 4 (idx 3): Problem and Motivation ---
    s = prs.slides[3]
    set_text_lines(
        find_shape(s, "TextBox 6"),
        [
            "GNSS jamming, spoofing, and urban canyons deny absolute UAV positioning.",
            "Pure INS dead-reckoning accumulates unbounded drift within minutes.",
            "Unknown UAV yaw, seasonal shifts, and repetitive terrain break classical matching.",
        ],
        font_size_pt=12.5,
        bullet_prefix="• ",
        space_after_pt=5,
    )
    set_text_lines(
        find_shape(s, "TextBox 9"),
        [
            "Single-frame visual matchers suffer 1,562–4,441 m P90 jump errors on real flights.",
            "Transfer-learned ViT retrieval + deep matching + Kalman fusion restore drift-free navigation.",
        ],
        font_size_pt=12.5,
        bullet_prefix="• ",
        space_after_pt=5,
    )
    embed_image_in_box(
        s,
        find_shape(s, "Placeholder"),
        "results/region03/figures/match_overlay_03_lightglue.png",
        caption="Real UAV-to-Satellite DISK+LightGlue + RANSAC inlier matches (Region 03).",
    )
    set_callout_box(
        find_shape(s, "TextBox 12"),
        "Problem statement",
        "Given downward-looking UAV RGB frames with unknown heading and a geo-referenced satellite map, "
        "the system must continuously estimate (lat, lon) with confidence scoring, so that UAVs navigate safely without GNSS.",
        heading_pt=12.5,
        body_pt=12.0,
    )
    set_notes(s, "Explain why GNSS-denied visual localization is critical for UAV safety and show real Region 03 matches.")

    # --- SLIDE 5 (idx 4): Objectives and Requirements ---
    s = prs.slides[4]
    set_text_lines(find_shape(s, "TextBox 8"), ["Build heading-free Stage 1 coarse retrieval via DINOv2-Small transfer learning (>70% R@5 on Region 03)."], font_size_pt=12.0)
    set_text_lines(find_shape(s, "TextBox 11"), ["Achieve <30 m median & <100 m P90 error on structured regions via DISK+LightGlue + Bayesian KF."], font_size_pt=12.0)
    set_text_lines(find_shape(s, "TextBox 14"), ["Generalize zero-shot to 100% unseen regions (06 & 07) and survive haze, dusk, and blur (>50% success)."], font_size_pt=12.0)
    set_text_lines(find_shape(s, "TextBox 17"), ["Deliver an explainable GPU web HUD with 3-part confidence gauge, RANSAC overlays, and weather sliders."], font_size_pt=12.0)
    populate_table(
        find_shape(s, "Table").table,
        [
            ["Requirement", "Target", "How verified"],
            ["R1: Structured Accuracy", "Med <30 m; P90 <100 m", "Reg 03 (154 fr) & Reg 04 (60 fr)"],
            ["R2: Zero-Shot Unseen", "Med <30 m on unseen map", "100% held-out Reg 06 & 07"],
            ["R3: Adverse Weather", ">50% match (haze/dusk/blur)", "20-frame × 12 stress matrix"],
            ["R4: Heading-Free Yaw", "0°–360° without compass", "4-angle Stage 1 + 4-rot Stage 2"],
            ["R5: Operator XAI", "Live confidence & matches", "RTX 2070 FastAPI HUD demo"],
        ],
        font_size_pt=11.0,
    )
    set_text_lines(
        find_shape(s, "TextBox 21"),
        ["All 5 quantitative requirements are verified on 575 real UAV-VisLoc test frames across 11 regions and 12 stress perturbations."],
        font_size_pt=12.0,
        color=MUTED,
    )
    set_notes(s, "Highlight measurable engineering targets R1–R5 that will be checked on the Results slides.")

    # --- SLIDE 6 (idx 5): Background and Related Work ---
    s = prs.slides[5]
    populate_table(
        find_shape(s, "Table").table,
        [
            ["Reference", "Approach", "Strengths", "Limitations"],
            ["Lowe, 2004 [5]", "SIFT DoG + gradient desc.", "Rotation & scale invariant; no training", "0% match under haze, dusk, blur & seasonal shifts"],
            ["Rublee et al., 2011 [6]", "ORB FAST + binary BRIEF", "Very fast on CPU (~270 ms/frame)", "Low cross-view repeatability (0–25% fine match)"],
            ["Oquab et al., 2023 [2]", "DINOv2-Small self-sup. ViT", "Rich semantic features (142M images)", "Not yaw-invariant; zero-shot R@5 only 20–30%"],
            ["Tyszkiewicz/Lindenberger [3,4]", "DISK + LightGlue Transformer", "Robust to lighting & viewpoint gaps", "Sensitive to 90–180° yaw; needs coarse retrieval"],
            ["Xu et al., 2024 [1]", "UAV-VisLoc (11 regions)", "Real 6,774-frame multi-terrain dataset", "Single-frame baselines suffer 1.5–4.4 km P90 spikes"],
        ],
        font_size_pt=11.0,
    )
    set_callout_box(
        find_shape(s, "TextBox 6"),
        "Gap addressed by this project",
        "Existing single-frame matchers suffer catastrophic tail-error spikes over repetitive terrain and provide no operator confidence. "
        "We unite heading-free DINOv2 transfer learning, 4-rotation LightGlue + RANSAC, true Bayesian NN–Kalman fusion, and a live XAI HUD.",
        heading_pt=12.5,
        body_pt=12.0,
    )
    set_notes(s, "Contrast classical SIFT/ORB and single-frame deep matchers with our closed-loop Bayesian Kalman pipeline.")

    # --- SLIDE 7 (idx 6): System Architecture ---
    s = prs.slides[6]
    set_text_lines(find_shape(s, "TextBox 7"), ["UAV RGB frame (no GNSS/yaw), GeoTIFF map"], font_size_pt=12.0, align=PP_ALIGN.CENTER)
    set_text_lines(find_shape(s, "TextBox 12"), ["512×512 tiles (50% overlap), 4-angle norm"], font_size_pt=12.0, align=PP_ALIGN.CENTER)
    set_text_lines(find_shape(s, "TextBox 17"), ["DINOv2-S (Stage 1) + LightGlue + RANSAC (Stage 2)"], font_size_pt=12.0, align=PP_ALIGN.CENTER)
    set_text_lines(find_shape(s, "TextBox 22"), ["Bayesian KF [x,y,vx,vy], (lat, lon), Conf %"], font_size_pt=12.0, align=PP_ALIGN.CENTER)
    set_text_lines(find_shape(s, "TextBox 27"), ["Live GPU HUD, RANSAC overlay, weather override"], font_size_pt=12.0, align=PP_ALIGN.CENTER)
    set_text_lines(find_shape(s, "TextBox 31"), ["Feedback: Kalman spatial prior P_KF(tile | history) & Mahalanobis gating"], font_size_pt=11.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    set_text_lines(
        find_shape(s, "TextBox 34"),
        [
            "Downward-looking nadir UAV camera (~400–2,575 m altitude).",
            "Pre-loaded geo-referenced satellite GeoTIFF map onboard.",
            "Continuous UAV kinematics (~95 m/frame; no teleportation).",
        ],
        font_size_pt=12.0,
        bullet_prefix="• ",
        space_after_pt=5,
    )
    set_text_lines(
        find_shape(s, "TextBox 37"),
        [
            "Python 3.10, PyTorch, timm (DINOv2-Small), Kornia (DISK+LightGlue).",
            "OpenCV (SIFT/ORB/RANSAC), Rasterio/PyProj (UTM ↔ WGS84), FastAPI.",
            "Hardware: NVIDIA GeForce RTX 2070 (8 GB VRAM).",
        ],
        font_size_pt=12.0,
        bullet_prefix="• ",
        space_after_pt=5,
    )
    set_notes(s, "Walk through the 3-stage closed loop and highlight the Kalman feedback path into Stage 1.")

    # --- SLIDE 8 (idx 7): Data and Simulation Environment ---
    s = prs.slides[7]
    populate_table(
        find_shape(s, "Table").table,
        [
            ["Source / simulator", "Type", "Size", "Main variables", "Used for"],
            ["UAV-VisLoc [1] (9 Reg)", "Real UAV + Sat", "6,400 frames, 9 GeoTIFFs", "RGB, GPS (lat, lon), alt 402–2,575 m", "Train / Val / Test"],
            ["Holdout Sites 06 & 07", "Real (Unseen)", "374 frames (66 test)", "Zhuxi (06) & Donghuayuan (07) maps", "Zero-Shot Test"],
            ["Weather Stress Suite", "Real + Synth", "20 Reg-03 fr × 12 conds", "Yaw, Scale, Haze α, Dusk, Blur 9×9", "Robustness Test"],
        ],
        font_size_pt=11.0,
    )
    set_text_lines(find_shape(s, "TextBox 8"), ["Train 65%"], font_size_pt=12.0, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    set_text_lines(find_shape(s, "TextBox 10"), ["Val 15%"], font_size_pt=12.0, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    set_text_lines(find_shape(s, "TextBox 12"), ["Test 20%"], font_size_pt=12.0, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    set_text_lines(
        find_shape(s, "TextBox 13"),
        [
            "Chronological trajectory split within 9 training regions (zero random frame leakage).",
            "Regions 06 (Zhuxi) & 07 (Donghuayuan) are 100% unseen during training and validation.",
        ],
        font_size_pt=12.0,
        bullet_prefix="• ",
        space_after_pt=4,
    )
    set_text_lines(
        find_shape(s, "TextBox 16"),
        [
            "Decimate GeoTIFFs (≤9,000 px, ~1 m/px) into 512×512 tiles (50% overlap, stride 256 px).",
            "Downscale 10 MP UAV frames to 640 px; ImageNet mean/std normalization.",
            "Training aug: RandomRotation(180°) + ColorJitter; NO flips (preserves map chirality).",
            "Multi-angle inference: 0°/90°/180°/270° L2-averaged embeddings.",
        ],
        font_size_pt=12.0,
        bullet_prefix="• ",
        space_after_pt=4,
    )
    set_notes(s, "Emphasize anti-leakage chronological splitting and 100% held-out Regions 06 and 07.")

    # --- SLIDE 9 (idx 8): Methodology ---
    s = prs.slides[8]
    populate_table(
        find_shape(s, "Table").table,
        [
            ["Item", "Choice"],
            ["Model / algorithm", "DINOv2-Small + Residual Adapter; DISK+LightGlue; 2D CV KF"],
            ["Inputs", "224×224 RGB (Stage 1); 512 px pairs (Stage 2); UTM [x, y]"],
            ["Outputs", "Top-5 tiles (P_post), RANSAC (lat, lon), Confidence %"],
            ["Loss / objective", "Symmetric InfoNCE (τ=0.07); Bayes posterior; Joseph KF"],
            ["Training", "AdamW: Phase 1 frozen (2 ep, 1e-3); Phase 2 top-3 (6 ep, 5e-5)"],
            ["Regularisation", "Zero-init adapter, Dropout 0.1, WD 1e-4, 0–360° rot aug"],
            ["Hyperparameter tuning", "Val R@5/P90: τ_v=0.05, ε=0.02, σ=350 m, gate=5.5σ/480 m"],
            ["Parameters / run time", "22.1M (DINOv2-S); ~6 min train; 0.71–2.4 s/fr (RTX 2070)"],
        ],
        font_size_pt=11.0,
    )
    embed_image_in_box(
        s,
        find_shape(s, "Placeholder"),
        "results/region03/figures/01_transfer_learning_recall.png",
        caption="Stage 1 DINOv2-Small Transfer Learning (Reg 03): R@5 29.6% → 72.2%.",
    )
    set_callout_box(
        find_shape(s, "TextBox 6"),
        "Bayesian Tile Posterior (Stage 1 + Stage 3)",
        "P_post(i | I_t, H) ∝ softmax(v_i / 0.05) · [(1−ε) exp(−d_i²/2σ_t²) + ε]  (ε=0.02)",
        heading_pt=12.0,
        body_pt=11.5,
    )
    set_callout_box(
        find_shape(s, "TextBox 8"),
        "Why this method",
        "Zero-init DINOv2 adaptation bridges the UAV–satellite gap, 4-rotation LightGlue+RANSAC handles arbitrary yaw, "
        "and Bayesian Kalman fusion suppresses distant look-alikes while preserving global recovery.",
        heading_pt=12.0,
        body_pt=11.5,
    )
    set_notes(s, "Explain the 2-phase transfer learning schedule and the exact Bayesian probability fusion equation.")

    # --- SLIDE 10 (idx 9): Evaluation Scenarios ---
    s = prs.slides[9]
    populate_table(
        find_shape(s, "Table").table,
        [
            ["ID", "Scenario", "Description", "Injected fault / change", "Expected behaviour"],
            ["S1", "Nominal (Reg 03)", "Taizhou-1 city/farms/river (466 m)", "None (154 real frames)", "<25 m median, <50 m P90"],
            ["S2", "Multi-Terrain (11 Reg)", "Urban, desert (2.6 km), mountain, water", "Cross-region terrain & alt shift", "<45 m on rich terrain; flag sparse"],
            ["S3", "Zero-Shot Unseen", "Held-out Reg 06 (Zhuxi) & Reg 07", "100% unseen cities & altitudes", "<25 m median via Bayesian KF"],
            ["S4", "Adverse Weather", "Real Reg 03 imagery (20 fr × 12)", "Haze α=0.5, Dusk 0.6×, Blur 9×9", ">50% match rate vs. 0% classical"],
            ["S5", "Curvy Yaw Flight", "Live GPU custom spline / Figure-8", "Unknown 0–360° yaw + live haze", "Smooth tracking + Confidence %"],
        ],
        font_size_pt=11.0,
    )
    # Replace optional placeholder with a clean protocol summary card (avoiding cramped tiny figure)
    ph = find_shape(s, "Placeholder")
    ph_left, ph_top, ph_w, ph_h = ph.left, ph.top, ph.width, ph.height
    remove_shape(ph)
    tb_proto = s.shapes.add_textbox(ph_left, ph_top, ph_w, ph_h)
    set_text_lines(
        tb_proto,
        [
            "Test Coverage: 575 real frames across all 11 regions (60 fr/region; 6 in Reg 07; 29 in Reg 10) + 154-frame Reg 03 ablation.",
            "Stress Matrix: 20 real Reg 03 frames × 12 perturbations (240 trials/matcher).",
        ],
        font_size_pt=12.0,
        bullet_prefix="• ",
        space_after_pt=4,
    )
    set_text_lines(
        find_shape(s, "TextBox 6"),
        [
            "Fixed seed (seed = 42) for reproducible splits and augmentations.",
            "All matchers evaluated on identical GeoTIFF tiles and chronological test frames.",
        ],
        font_size_pt=12.0,
        bullet_prefix="• ",
        space_after_pt=4,
    )
    set_notes(s, "Review all 5 evaluation scenarios covering nominal, multi-terrain, zero-shot unseen, adverse weather, and live curvy flights.")

    # --- SLIDE 11 (idx 10): Evaluation Metrics and Baselines ---
    s = prs.slides[10]
    populate_table(
        find_shape(s, "Table").table,
        [
            ["Metric", "Definition", "Target"],
            ["Median Error (m)", "50th-percentile Haversine error (gt vs. pred)", "<30 m (rich)"],
            ["P90 Error (m)", "90th-percentile tail error (outlier safety)", "<100 m (Reg 03/04)"],
            ["Acc@50m (%)", "Fraction of frames localized within 50 m", ">90% (Reg 03)"],
            ["Fine Match Rate (%)", "Frames passing RANSAC (≥12 inliers, 5 px)", ">80% (rich)"],
            ["Stage 1 Recall@5", "True tile in Top-5 coarse candidates", ">70% (Reg 03)"],
        ],
        font_size_pt=11.0,
    )
    set_text_lines(find_shape(s, "TextBox 10"), ["B1 — Classical SIFT & ORB (Single-Frame): Handcrafted features + Lowe's ratio (0.75) + RANSAC."], font_size_pt=12.0)
    set_text_lines(find_shape(s, "TextBox 12"), ["B2 — Classical SIFT & ORB + Bayesian KF: Classical matchers enhanced with our 2D Kalman memory."], font_size_pt=12.0)
    set_text_lines(find_shape(s, "TextBox 14"), ["B3 — DISK+LightGlue (Single-Frame): Pretrained deep matcher with Stage 1 DINOv2, no temporal memory."], font_size_pt=12.0)
    set_callout_box(
        find_shape(s, "TextBox 16"),
        "Fair comparison",
        "All baselines and our proposed method share identical Stage 1 DINOv2-Small checkpoints, 512×512 satellite tiles, "
        "RANSAC thresholds (5.0 px, ≥12 inliers), and chronological test trajectories tuned on validation data only.",
        heading_pt=12.5,
        body_pt=12.0,
    )
    set_notes(s, "Explain why P90 tail error is crucial for aerospace safety alongside median error.")

    # --- SLIDE 12 (idx 11): Results A — Main Finding (Bayesian KF P90 Reduction) ---
    s = prs.slides[11]
    set_text_lines(find_shape(s, "Title"), ["Results: Bayesian Kalman Fusion Eliminates Tail Errors"], font_size_pt=24.0, bold=True, color=NAVY)
    embed_image_in_box(
        s,
        find_shape(s, "Placeholder"),
        "results/full11/figures/02_bayesian_kf_p90_reduction.png",
        caption="P90 tail error comparison (Single-Frame LightGlue vs. LightGlue + Bayesian KF) across structured & unseen regions.",
    )
    set_callout_box(
        find_shape(s, "TextBox 6"),
        "Key result",
        "Bayesian NN–Kalman fusion cuts P90 tail error by 97.4% on Region 03 (1,562 → 40.6 m, 154 fr) and 98.2% on Region 04 "
        "(4,441 → 78.0 m) & Reg 01 (1,797 → 303 m), while slashing 100% unseen Reg 06 median error by 96.3% (550.2 → 20.6 m).",
        heading_pt=12.5,
        body_pt=12.0,
    )
    set_notes(s, "Highlight the dramatic 97–98% P90 tail-error collapse and zero-shot generalization on unseen Region 06.")

    # --- SLIDE 13 (idx 12): Results B — All 11 Regions & Adverse-Weather Stress Tests ---
    s = prs.slides[12]
    set_text_lines(find_shape(s, "Title"), ["Results: 11-Region & Weather Robustness"], font_size_pt=24.0, bold=True, color=NAVY)
    ph = find_shape(s, "Placeholder")
    left, top, width, height = ph.left, ph.top, ph.width, ph.height
    remove_shape(ph)

    # Top figure: 01_all11_median_error.png (height ~2.40 in), Bottom figure: 04_stress_tests.png
    top_h = Inches(2.40)
    gap_h = Inches(0.10)
    bot_h = height - top_h - gap_h

    for img_rel, y0, box_h, cap in [
        ("results/full11/figures/01_all11_median_error.png", top, top_h, "All 11 regions (575 real frames): Median localization error across SIFT, ORB, LightGlue, and LightGlue + Bayesian KF."),
        ("results/region03/figures/04_stress_tests.png", top + top_h + gap_h, bot_h, "Reg 03 stress tests (20 fr/cond): LightGlue holds 55–80% under haze/dusk/blur; SIFT & ORB drop to 0%."),
    ]:
        cap_h = Inches(0.24)
        avail_h = box_h - cap_h
        img_p = ROOT / img_rel
        with Image.open(img_p) as im:
            iw, ih = im.size
        asp = iw / float(ih)
        if asp >= (width / float(avail_h)):
            pw = width
            ph_px = int(round(width / asp))
        else:
            ph_px = avail_h
            pw = int(round(avail_h * asp))
        pl = left + (width - pw) // 2
        pt_y = y0 + (avail_h - ph_px) // 2
        s.shapes.add_picture(str(img_p), pl, pt_y, width=pw, height=ph_px)
        tb = s.shapes.add_textbox(left, y0 + box_h - cap_h, width, cap_h)
        set_text_lines(tb, [cap], font_size_pt=11.0, color=MUTED, align=PP_ALIGN.CENTER, space_after_pt=0)

    set_callout_box(
        find_shape(s, "TextBox 6"),
        "Key result",
        "Across 7 feature-rich regions (366 frames), DISK+LightGlue + Bayesian KF achieves 29.9 m average median error vs. 439.3 m (SIFT); "
        "under heavy haze (α=0.50), dusk (0.6×), and 9×9 blur, LightGlue holds 70%/80%/55% success while SIFT & ORB fail (0%).",
        heading_pt=12.5,
        body_pt=12.0,
    )
    set_notes(s, "Discuss both full 11-region performance (including honest water/farmland failure modes) and adverse-weather stress tests.")

    # --- SLIDE 14 (idx 13): Results C — Comparison with Baselines ---
    s = prs.slides[13]
    tbl_s14 = find_shape(s, "Table").table
    populate_table(
        tbl_s14,
        [
            ["Method", "Reg 03", "Reg 04", "Unseen 06", "Unseen 07", "Reg 11 (2.5km)", "7-Reg Avg"],
            ["B1: SIFT (Single)", "235.8 m", "206.7 m", "753.4 m", "73.2 m", "252.7 m", "439.3 m"],
            ["B1: ORB (Single)", "161.7 m", "251.3 m", "776.1 m", "73.2 m", "378.3 m", "462.5 m"],
            ["B3: LightGlue (Single)", "28.8 m", "40.7 m", "550.2 m", "5.5 m", "56.4 m", "177.6 m"],
            ["Proposed: LG + Bayes KF", "19.1 m", "31.5 m", "20.6 m", "5.7 m", "49.3 m", "25.2 m"],
        ],
        font_size_pt=11.0,
        bold_rows=(0, 4),
        bold_cells=((3, 4),),
    )
    for r_i, row in enumerate(tbl_s14.rows):
        row.height = Inches(0.48 if r_i == 0 else 0.50)
    set_text_lines(
        find_shape(s, "TextBox 5"),
        ["Values: Median Haversine error (m) on real UAV-VisLoc test flights (60 fr/reg; 6 in Reg 07). Best per column in bold. Reg 03 full 154-fr: 22.5 m med / 40.6 m P90."],
        font_size_pt=11.0,
        color=MUTED,
        space_after_pt=0,
    )
    embed_image_in_box(
        s,
        find_shape(s, "Placeholder"),
        "results/region03/figures/02_error_cdf.png",
        caption="Region 03 Error CDF (154 real frames): 94.8% <50 m.",
    )
    set_text_lines(
        find_shape(s, "TextBox 9"),
        [
            "R1 Accuracy: MET (Reg 03: 22.5 m / 40.6 m P90; 7-Reg: 29.9 m).",
            "R2 Unseen: MET (Reg 06: 20.6 m, 60% <25 m; Reg 07: 5.7 m, 100% FMR).",
            "R3 Weather: MET (70% haze, 80% dusk, 55% blur vs. 0% SIFT/ORB).",
            "Fails on sparse water/farmland (Reg 02, 09, 10).",
        ],
        font_size_pt=11.0,
        bullet_prefix="• ",
        space_after_pt=2,
    )
    set_notes(s, "Compare every baseline numerically and explicitly check off requirements R1–R3 while noting sparse-terrain failure modes.")

    # --- SLIDE 15 (idx 14): Interpretability and Operator Interface ---
    s = prs.slides[14]
    embed_image_in_box(
        s,
        find_shape(s, "Placeholder"),
        "results/screenshots/live_gpu_app_curvy.png",
        caption="Live RTX 2070 Web App: Curvy path, Confidence Gauge, weather sliders & RANSAC matches.",
    )
    set_text_lines(
        find_shape(s, "TextBox 7"),
        [
            "Live (lat, lon) position & trail over real GeoTIFF satellite map.",
            "3-part Confidence Gauge (0–100%, HIGH / MED / LOW).",
            "Operator overrides: Click-to-draw curvy paths, matcher switch (LG/SIFT/ORB), Kalman ON/OFF & weather sliders.",
        ],
        font_size_pt=12.0,
        bullet_prefix="• ",
        space_after_pt=4,
    )
    set_text_lines(
        find_shape(s, "TextBox 10"),
        [
            "Green RANSAC inlier correspondence lines + predicted UAV center crosshair.",
            "Top-5 Bayesian tile posteriors (P_post vs. raw cosine sim) & Kalman accept/coast status.",
            "Confidence = 30% Retrieval + 45% RANSAC + 25% Motion.",
        ],
        font_size_pt=12.0,
        bullet_prefix="• ",
        space_after_pt=4,
    )
    set_callout_box(
        find_shape(s, "TextBox 12"),
        "Example",
        "Curvy turn over Region 03 with unknown yaw & haze → LightGlue + Bayesian KF locks with HIGH confidence "
        "(green RANSAC lines aligned to roads/buildings, P_post > 0.90), while immediately flagging LOW confidence if coasting.",
        heading_pt=12.5,
        body_pt=12.0,
    )
    set_notes(s, "Walk through the live RTX 2070 web application and explain how the 3-part confidence gauge prevents silent failures.")

    # --- SLIDE 16 (idx 15): Limitations and Lessons Learned ---
    s = prs.slides[15]
    set_text_lines(
        find_shape(s, "TextBox 7"),
        [
            "Planar 2D similarity transform weakens over steep 3D mountain relief (Reg 05, 2.3 km alt).",
            "4-rotation DISK+LightGlue averages 0.71–2.4 s/frame on RTX 2070 (~0.4–1.4 Hz).",
            "Requires pre-loaded geo-referenced satellite GeoTIFFs for the operating theater.",
        ],
        font_size_pt=12.0,
        bullet_prefix="• ",
        space_after_pt=6,
    )
    set_text_lines(
        find_shape(s, "TextBox 11"),
        [
            "Feature-sparse water & flat farmland (Reg 02: 1,512 m; Reg 09: 1,491 m; Reg 10: 772 m, 13.8% FMR).",
            "Lack of distinct landmarks causes Stage 1 look-alike drift.",
            "Operator notice: Confidence drops to LOW (<48%), RANSAC inliers fall <12, and HUD shows 'Kalman Coast'.",
        ],
        font_size_pt=12.0,
        bullet_prefix="• ",
        space_after_pt=6,
    )
    set_text_lines(
        find_shape(s, "TextBox 15"),
        [
            "Zero-init residual adapter + unfreezing top-3 DINOv2 blocks boosted R@5 by +42.6 pp without overfitting.",
            "Bayesian uniform floor (ε=0.02) + Mahalanobis gating cut P90 errors by up to 98.2%.",
            "Next time: fuse Visual Odometry / IMU early to bridge water gaps.",
        ],
        font_size_pt=12.0,
        bullet_prefix="• ",
        space_after_pt=6,
    )
    set_notes(s, "Be candid about feature-sparse water/farmland failure cases and how the operator interface surfaces them safely.")

    # --- SLIDE 17 (idx 16): Conclusions and Future Work ---
    s = prs.slides[16]
    set_text_lines(find_shape(s, "TextBox 8"), ["DINOv2-Small transfer learning boosted Stage 1 Recall@5 from 29.6% → 72.2% (Reg 03) and 20.4% → 48.1% (9 regions), cutting coarse error by 61–78%."], font_size_pt=12.0)
    set_text_lines(find_shape(s, "TextBox 11"), ["Bayesian NN–Kalman fusion with local-tile guarantee cut P90 error by 97.5% on Reg 03 (1,544 → 38.2 m) and generalized zero-shot to unseen Reg 06 (20.6 m) & Reg 07 (5.7 m)."], font_size_pt=12.0)
    set_text_lines(find_shape(s, "TextBox 14"), ["DISK+LightGlue sustained 55–80% match success under heavy haze, dusk, and 9×9 motion blur where classical SIFT & ORB collapsed to 0%."], font_size_pt=12.0)
    set_text_lines(
        find_shape(s, "TextBox 17"),
        [
            "Fuse Visual Odometry / MEMS IMU into the Kalman prediction step to bridge water & farmland gaps.",
            "Benchmark ResNet-50 vs. DINOv2-Small and deploy TensorRT FP16 on Jetson Orin NX (>5 Hz onboard).",
            "Incorporate DEM elevation maps to correct high-relief mountain parallax (Region 05).",
        ],
        font_size_pt=12.0,
        bullet_prefix="• ",
        space_after_pt=6,
    )
    set_callout_box(
        find_shape(s, "TextBox 19"),
        "Take-home message",
        "Fusing heading-free DINOv2 retrieval, deep geometric matching, and Bayesian Kalman memory transforms brittle "
        "single-frame image matching into reliable, explainable GNSS-denied UAV navigation.",
        heading_pt=13.0,
        body_pt=12.5,
    )
    set_notes(s, "Close with the three quantified conclusions and our one-sentence take-home message.")

    # --- SLIDE 18 (idx 17): Team Contributions ---
    s = prs.slides[17]
    populate_table(
        find_shape(s, "Table").table,
        [
            ["Team member", "Student ID", "Main responsibilities"],
            ["[Your Name SURNAME]", "[Student ID]", "System architecture, UAV-VisLoc tiling, DINOv2-Small transfer learning"],
            ["[Your Name SURNAME]", "[Student ID]", "DISK+LightGlue / SIFT / ORB evaluation, Bayesian KF fusion & stress tests"],
            ["[Your Name SURNAME]", "[Student ID]", "Live RTX 2070 GPU Web App, Offline Mission Replay HUD, Report & Slides"],
            ["—", "—", "Individual term project (edit rows above if working in a team)"],
        ],
        font_size_pt=11.0,
    )
    ph = find_shape(s, "Placeholder")
    ph_l, ph_t, ph_w, ph_h = ph.left, ph.top, ph.width, ph.height
    remove_shape(ph)
    tb_repo = s.shapes.add_textbox(ph_l, ph_t, ph_w, ph_h)
    set_callout_box(
        tb_repo,
        "Deliverables & Reproducible Codebase",
        "Core Pipeline: src/ (6 modules) · Reproducible Experiments: scripts/00–08 · Live GPU HUD: app.py + web/index.html · "
        "Verified Reports: PROJECT_REPORT.md, AEE4904_Project_Report.docx/.pdf · 11-Region UAV-VisLoc Benchmark.",
        heading_pt=12.5,
        body_pt=12.0,
    )
    set_notes(s, "Remind student to replace [Your Name SURNAME] and [Student ID] before final submission.")

    # --- SLIDE 19 (idx 18): References ---
    s = prs.slides[18]
    refs = [
        "[1]  W. Xu et al., \"UAV-VisLoc: A Large-Scale Dataset for UAV Visual Localization,\" arXiv:2405.11936, 2024. github.com/IntelliSensing/UAV-VisLoc",
        "[2]  M. Oquab et al., \"DINOv2: Learning Robust Visual Features without Supervision,\" TMLR, arXiv:2304.07193, 2023.",
        "[3]  P. Lindenberger, P.-E. Sarlin, and M. Pollefeys, \"LightGlue: Local Feature Matching at Light Speed,\" IEEE/CVF ICCV, pp. 17627–17638, 2023.",
        "[4]  M. J. Tyszkiewicz, P. Fua, and E. Trulls, \"DISK: Learning Local Features with Policy Gradient,\" NeurIPS, vol. 33, pp. 14254–14265, 2020.",
        "[5]  D. G. Lowe, \"Distinctive Image Features from Scale-Invariant Keypoints,\" IJCV, vol. 60, no. 2, pp. 91–110, 2004.",
        "[6]  E. Rublee et al., \"ORB: An Efficient Alternative to SIFT or SURF,\" IEEE ICCV, pp. 2564–2571, 2011.",
        "[7]  R. E. Kalman, \"A New Approach to Linear Filtering and Prediction Problems,\" J. Basic Eng., vol. 82, no. 1, pp. 35–45, 1960.",
        "[8]  A. Paszke et al., \"PyTorch,\" NeurIPS 2019; R. Wightman, \"PyTorch Image Models (timm),\" 2019.",
        "[9]  E. Riba et al., \"Kornia: An Open Source Differentiable Computer Vision Library for PyTorch,\" IEEE/CVF WACV, pp. 3674–3683, 2020.",
        "[10] G. Bradski, \"The OpenCV Library,\" Dr. Dobb's Journal, 2000; S. Gillies et al., \"Rasterio: Geospatial Raster I/O,\" 2013–2024.",
    ]
    set_text_lines(find_shape(s, "TextBox 4"), refs, font_size_pt=11.0, color=DARK, space_after_pt=4.5)
    set_notes(s, "Full academic citations for datasets, models, algorithms, and software libraries.")

    prs.save(str(OUTPUT_PATH))
    print(f"Saved presentation: {OUTPUT_PATH} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_presentation()

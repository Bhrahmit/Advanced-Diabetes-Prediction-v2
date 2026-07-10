"""
pdf_report.py  —  Premium medical-grade PDF report for Diabetes Risk Assessment.
Uses ReportLab Platypus for professional, clinic-ready layout.
"""

import io
import math
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm, cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, KeepTogether, PageBreak, Flowable
)
from reportlab.pdfgen import canvas as pdfcanvas

# ─────────────────────────────────────────────────────────────
#  Colour Palette  (clinical, premium)
# ─────────────────────────────────────────────────────────────
C_NAVY       = colors.HexColor("#0f172a")   # deep navy headings
C_NAVY_MID   = colors.HexColor("#1e293b")   # section headers
C_TEAL       = colors.HexColor("#0d9488")   # primary accent (teal)
C_TEAL_LITE  = colors.HexColor("#f0fdfa")   # teal light bg
C_TEAL_MID   = colors.HexColor("#99f6e4")   # teal mid
C_INDIGO     = colors.HexColor("#4f46e5")   # secondary accent
C_INDIGO_LT  = colors.HexColor("#eef2ff")   # indigo light
C_GREEN      = colors.HexColor("#16a34a")
C_GREEN_LITE = colors.HexColor("#f0fdf4")
C_GREEN_BRD  = colors.HexColor("#86efac")
C_RED        = colors.HexColor("#dc2626")
C_RED_LITE   = colors.HexColor("#fef2f2")
C_RED_BRD    = colors.HexColor("#fca5a5")
C_AMBER      = colors.HexColor("#d97706")
C_AMBER_LT   = colors.HexColor("#fffbeb")
C_AMBER_BRD  = colors.HexColor("#fcd34d")
C_SLATE_DARK = colors.HexColor("#334155")
C_SLATE_MID  = colors.HexColor("#64748b")
C_SLATE_LITE = colors.HexColor("#f1f5f9")
C_SLATE_BRD  = colors.HexColor("#cbd5e1")
C_WHITE      = colors.white
C_BLACK      = colors.HexColor("#020617")

# Section accent colours per section number
SECTION_COLOURS = {
    1: colors.HexColor("#4f46e5"),   # indigo  – Patient Profile
    2: colors.HexColor("#0d9488"),   # teal    – Risk Result
    3: colors.HexColor("#7c3aed"),   # violet  – SHAP Analysis
    4: colors.HexColor("#16a34a"),   # green   – Diet Plan
    5: colors.HexColor("#ea580c"),   # orange  – Exercise Plan
    "disc": colors.HexColor("#dc2626"),  # red – Disclaimer
}


# ─────────────────────────────────────────────────────────────
#  Custom Flowable — Arc Risk Gauge
# ─────────────────────────────────────────────────────────────
class RiskGaugeFlowable(Flowable):
    """Draws a semi-circle gauge with the risk percentage needle."""

    def __init__(self, probability, prediction, width=170*mm, height=48*mm):
        Flowable.__init__(self)
        self.prob       = probability          # 0-100
        self.prediction = prediction
        self.width      = width
        self.height     = height

    def draw(self):
        c = self.canv
        w, h = self.width, self.height
        cx   = w / 2
        cy   = 6 * mm        # centre of arc (near bottom)
        r    = h - 6 * mm    # radius

        is_high = self.prediction == 1

        # ── Draw coloured wedge zones (semi-circle) ───────────────
        zone_starts  = [180, 120, 60]
        zone_extents = [-60, -60, -60]
        zone_colors  = [
            colors.HexColor("#dcfce7"),   # 0-29%  low  – green
            colors.HexColor("#fef9c3"),   # 30-59% mod  – amber
            colors.HexColor("#fee2e2"),   # 60-100% high – red
        ]
        for start_ang, extent, col in zip(zone_starts, zone_extents, zone_colors):
            c.setFillColor(col)
            c.setStrokeColor(colors.HexColor("#cbd5e1"))
            c.setLineWidth(0.4)
            c.wedge(cx - r, cy - r, cx + r, cy + r,
                    start_ang, extent, stroke=1, fill=1)

        # ── Inner white disc (turns wedge into a gauge arc) ───────
        inner_r = r * 0.58
        c.setFillColor(C_WHITE)
        c.setStrokeColor(colors.HexColor("#e2e8f0"))
        c.setLineWidth(0.8)
        c.circle(cx, cy, inner_r, stroke=1, fill=1)

        # ── Needle ────────────────────────────────────────────────
        angle_deg = 180 - (self.prob / 100.0) * 180
        angle_rad = math.radians(angle_deg)
        needle_r  = r * 0.85
        nx = cx + needle_r * math.cos(angle_rad)
        ny = cy + needle_r * math.sin(angle_rad)
        c.setStrokeColor(C_NAVY)
        c.setLineWidth(2.5)
        c.line(cx, cy, nx, ny)

        # Needle pivot dot
        c.setFillColor(C_NAVY)
        c.setStrokeColor(C_NAVY)
        c.circle(cx, cy, 3.5, stroke=0, fill=1)

        # ── Zone labels (Low / Mod / High) ────────────────────────
        label_r = r * 1.10
        c.setFont("Helvetica-Bold", 6)
        label_items = [
            (15,  "LOW",  C_GREEN),
            (50,  "MOD",  C_AMBER),
            (85,  "HIGH", C_RED),
        ]
        for pct_pos, lbl, lcol in label_items:
            a  = math.radians(180 - (pct_pos / 100.0) * 180)
            lx = cx + label_r * math.cos(a)
            ly = cy + label_r * math.sin(a)
            c.setFillColor(lcol)
            c.drawCentredString(lx, ly - 3, lbl)

        # ── Central text: percentage + verdict ────────────────────
        col_txt = C_RED if is_high else C_GREEN
        verdict = "HIGH RISK" if is_high else "LOW RISK"
        c.setFillColor(col_txt)
        c.setFont("Helvetica-Bold", 17)
        c.drawCentredString(cx, cy - 2.5 * mm, f"{self.prob:.1f}%")
        c.setFont("Helvetica-Bold", 6.5)
        c.drawCentredString(cx, cy - 6.5 * mm, verdict)

    def wrap(self, availWidth, availHeight):
        return self.width, self.height


# ─────────────────────────────────────────────────────────────
#  Page Header / Footer canvas callback
# ─────────────────────────────────────────────────────────────
def _header_footer(canv, doc):
    canv.saveState()
    W, H = A4

    # ── Header: deep navy bar + accent stripe ─────────────────────
    canv.setFillColor(C_NAVY)
    canv.rect(0, H - 20*mm, W, 20*mm, fill=1, stroke=0)

    # Teal accent strip on left
    canv.setFillColor(C_TEAL)
    canv.rect(0, H - 20*mm, 4*mm, 20*mm, fill=1, stroke=0)

    # Clinic / org name
    canv.setFont("Helvetica-Bold", 11)
    canv.setFillColor(C_WHITE)
    canv.drawString(9*mm, H - 10*mm, "AI Diabetes Risk Assessment")

    # Sub-line
    canv.setFont("Helvetica", 7.5)
    canv.setFillColor(colors.HexColor("#94a3b8"))
    canv.drawString(9*mm, H - 15*mm, "3-Model AI Ensemble  |  Confidential Patient Report")

    # Date right-aligned
    canv.setFont("Helvetica", 8)
    canv.setFillColor(colors.HexColor("#94a3b8"))
    date_str = f"Generated: {datetime.now().strftime('%d %B %Y, %H:%M')}"
    canv.drawRightString(W - 12*mm, H - 10*mm, date_str)

    # ── Footer ────────────────────────────────────────────────────
    # Thin top rule
    canv.setStrokeColor(C_SLATE_BRD)
    canv.setLineWidth(0.5)
    canv.line(12*mm, 13*mm, W - 12*mm, 13*mm)

    canv.setFont("Helvetica", 6.5)
    canv.setFillColor(C_SLATE_MID)
    canv.drawString(12*mm, 8*mm,
        "DISCLAIMER: This AI-generated report is for informational purposes ONLY. "
        "It is NOT a medical diagnosis. Consult a qualified physician.")
    canv.setFont("Helvetica-Bold", 7.5)
    canv.setFillColor(C_NAVY)
    canv.drawRightString(W - 12*mm, 8*mm, f"Page {doc.page}")

    canv.restoreState()


# ─────────────────────────────────────────────────────────────
#  Cover Page canvas callback  (first page only)
# ─────────────────────────────────────────────────────────────
def _cover_page(canv, doc):
    """Decorative cover elements drawn before the body flowables."""
    canv.saveState()
    W, H = A4

    # ── Top banner (navy) ─────────────────────────────────────────
    canv.setFillColor(C_NAVY)
    canv.rect(0, H - 62*mm, W, 62*mm, fill=1, stroke=0)

    # Teal left accent pillar
    canv.setFillColor(C_TEAL)
    canv.rect(0, H - 62*mm, 5*mm, 62*mm, fill=1, stroke=0)

    # Decorative circle top-right
    canv.setFillColor(colors.HexColor("#1e3a5f"))
    canv.circle(W - 22*mm, H - 15*mm, 28*mm, fill=1, stroke=0)
    canv.setFillColor(colors.HexColor("#164e63"))
    canv.circle(W - 8*mm, H - 55*mm, 18*mm, fill=1, stroke=0)

    # Hospital icon area (simple cross symbol)
    canv.setFillColor(C_TEAL)
    canv.setFont("Helvetica-Bold", 28)
    canv.drawString(12*mm, H - 28*mm, "+")

    canv.setFont("Helvetica-Bold", 18)
    canv.setFillColor(C_WHITE)
    canv.drawString(26*mm, H - 26*mm, "AI Diabetes Risk")
    canv.setFont("Helvetica-Bold", 16)
    canv.setFillColor(C_TEAL_MID)
    canv.drawString(26*mm, H - 37*mm, "Assessment Report")

    canv.setFont("Helvetica", 8.5)
    canv.setFillColor(colors.HexColor("#94a3b8"))
    canv.drawString(12*mm, H - 50*mm,
        "3-Model AI Ensemble  |  Clinical + Lifestyle + Biometric  |  SHAP Explainability")

    # Date band
    canv.setFont("Helvetica", 8)
    date_str = f"Generated: {datetime.now().strftime('%d %B %Y, %H:%M')}"
    canv.drawRightString(W - 12*mm, H - 50*mm, date_str)

    # ── Horizontal rule below banner ──────────────────────────────
    canv.setStrokeColor(C_TEAL)
    canv.setLineWidth(2)
    canv.line(0, H - 64*mm, W, H - 64*mm)

    # ── Footer ────────────────────────────────────────────────────
    canv.setStrokeColor(C_SLATE_BRD)
    canv.setLineWidth(0.5)
    canv.line(12*mm, 13*mm, W - 12*mm, 13*mm)
    canv.setFont("Helvetica", 6.5)
    canv.setFillColor(C_SLATE_MID)
    canv.drawString(12*mm, 8*mm,
        "DISCLAIMER: This AI-generated report is for informational purposes ONLY. "
        "It is NOT a medical diagnosis. Consult a qualified physician.")
    canv.setFont("Helvetica-Bold", 7.5)
    canv.setFillColor(C_NAVY)
    canv.drawRightString(W - 12*mm, 8*mm, f"Page {doc.page}")

    canv.restoreState()


# ─────────────────────────────────────────────────────────────
#  Typography Styles
# ─────────────────────────────────────────────────────────────
def _styles():
    s = {}

    s["report_title"] = ParagraphStyle("report_title",
        fontSize=22, fontName="Helvetica-Bold",
        textColor=C_WHITE, alignment=TA_LEFT, spaceAfter=3, leading=26)

    s["report_subtitle"] = ParagraphStyle("report_subtitle",
        fontSize=9, fontName="Helvetica",
        textColor=colors.HexColor("#94a3b8"),
        alignment=TA_LEFT, spaceAfter=0)

    s["section_heading"] = ParagraphStyle("section_heading",
        fontSize=10, fontName="Helvetica-Bold",
        textColor=C_WHITE, alignment=TA_LEFT,
        spaceAfter=0, spaceBefore=0, leftIndent=6, leading=14)

    s["section_sub"] = ParagraphStyle("section_sub",
        fontSize=7.5, fontName="Helvetica",
        textColor=colors.HexColor("#94a3b8"),
        alignment=TA_LEFT, spaceAfter=0, leftIndent=6, leading=11)

    s["body"] = ParagraphStyle("body",
        fontSize=8.5, fontName="Helvetica",
        textColor=C_SLATE_DARK, leading=13,
        alignment=TA_JUSTIFY, spaceAfter=4)

    s["body_bold"] = ParagraphStyle("body_bold",
        fontSize=8.5, fontName="Helvetica-Bold",
        textColor=C_NAVY, leading=13, spaceAfter=2)

    s["small"] = ParagraphStyle("small",
        fontSize=7.5, fontName="Helvetica",
        textColor=C_SLATE_MID, leading=11)

    s["small_bold"] = ParagraphStyle("small_bold",
        fontSize=7.5, fontName="Helvetica-Bold",
        textColor=C_SLATE_DARK, leading=11)

    s["label"] = ParagraphStyle("label",
        fontSize=7, fontName="Helvetica-Bold",
        textColor=C_SLATE_MID, leading=10,
        spaceAfter=1, spaceBefore=0)

    s["table_header"] = ParagraphStyle("table_header",
        fontSize=7.5, fontName="Helvetica-Bold",
        textColor=C_WHITE, leading=10, alignment=TA_CENTER)

    s["table_cell"] = ParagraphStyle("table_cell",
        fontSize=8, fontName="Helvetica",
        textColor=C_SLATE_DARK, leading=11)

    s["tip"] = ParagraphStyle("tip",
        fontSize=8, fontName="Helvetica",
        textColor=colors.HexColor("#92400e"),
        leading=12, alignment=TA_JUSTIFY)

    s["risk_pct_high"] = ParagraphStyle("risk_pct_high",
        fontSize=36, fontName="Helvetica-Bold",
        textColor=C_RED, alignment=TA_CENTER, leading=40)

    s["risk_pct_low"] = ParagraphStyle("risk_pct_low",
        fontSize=36, fontName="Helvetica-Bold",
        textColor=C_GREEN, alignment=TA_CENTER, leading=40)

    s["verdict_high"] = ParagraphStyle("verdict_high",
        fontSize=13, fontName="Helvetica-Bold",
        textColor=C_RED, alignment=TA_CENTER, leading=16)

    s["verdict_low"] = ParagraphStyle("verdict_low",
        fontSize=13, fontName="Helvetica-Bold",
        textColor=C_GREEN, alignment=TA_CENTER, leading=16)

    s["food_item"] = ParagraphStyle("food_item",
        fontSize=8, fontName="Helvetica-Bold",
        textColor=C_NAVY, leading=11, spaceAfter=1)

    s["food_reason"] = ParagraphStyle("food_reason",
        fontSize=7, fontName="Helvetica",
        textColor=C_SLATE_MID, leading=10)

    s["cover_kv_lbl"] = ParagraphStyle("cover_kv_lbl",
        fontSize=7, fontName="Helvetica-Bold",
        textColor=colors.HexColor("#94a3b8"),
        leading=10, spaceAfter=1)

    s["cover_kv_val"] = ParagraphStyle("cover_kv_val",
        fontSize=9, fontName="Helvetica-Bold",
        textColor=C_WHITE, leading=12)

    return s


# ─────────────────────────────────────────────────────────────
#  Component Builders
# ─────────────────────────────────────────────────────────────

def _section_header(title: str, subtitle: str, s: dict, colour=None) -> list:
    """Premium section header — coloured bar with icon + subtitle."""
    bg = colour or C_NAVY_MID
    data = [[
        Paragraph(title, s["section_heading"]),
        Paragraph(subtitle, s["section_sub"]),
    ]]
    tbl = Table(data, colWidths=[90*mm, 78*mm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), bg),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 8),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 8),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN",         (1, 0), (1, -1), "RIGHT"),
        ("ROUNDEDCORNERS", [3]),
    ]))
    return [Spacer(1, 6*mm), tbl, Spacer(1, 4*mm)]


def _kv_row(label, value, s, label_col=38*mm, value_col=47*mm,
            label_bg=C_SLATE_LITE, value_bg=C_WHITE):
    """Single key-value row for the patient profile."""
    return Table([
        [Paragraph(label, s["label"]), Paragraph(str(value), s["body_bold"])]
    ], colWidths=[label_col, value_col],
    style=TableStyle([
        ("BACKGROUND",    (0, 0), (0, 0), label_bg),
        ("BACKGROUND",    (1, 0), (1, 0), value_bg),
        ("GRID",          (0, 0), (-1, -1), 0.4, C_SLATE_BRD),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 7),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ]))


def _patient_profile_table(patient_data, plan, s) -> Table:
    """Three-section patient summary: Demographics, Clinical/Biometric, Lifestyle."""
    bmi     = patient_data.get("bmi", 0)
    bmi_cat = plan.get("bmi_category", "---").title()
    bp      = patient_data.get('blood_pressure')
    insulin_val = patient_data.get('insulin')
    hba1c   = patient_data.get('HbA1c_level')
    glucose = patient_data.get('blood_glucose_level')

    # Build family history detail string
    fam_parts = []
    if patient_data.get("parent_with_diabetes"):    fam_parts.append("Parent")
    if patient_data.get("sibling_with_diabetes"):   fam_parts.append("Sibling")
    if patient_data.get("grandparent_with_diabetes"): fam_parts.append("Grandparent")
    if patient_data.get("two_or_more_relatives"):   fam_parts.append("2+ Relatives")
    fam_str = ", ".join(fam_parts) if fam_parts else "None reported"

    # Column A: Demographics + vitals
    left_rows = [
        ("Patient Name",     patient_data.get("name", "Anonymous Patient")),
        ("Age",              f"{patient_data.get('age', '---')} years"),
        ("Gender",           patient_data.get("gender", "---").title()),
        ("Height / Weight",  f"{patient_data.get('height', '---')} m / {patient_data.get('weight', '---')} kg"),
        ("BMI",              f"{bmi:.1f}  ({bmi_cat})"),
        ("Smoking History",  patient_data.get("smoking_history", "---").replace("_", " ").title()),
    ]
    # Column B: Clinical & biometric
    right_rows = [
        ("HbA1c Level",      f"{hba1c}%" if hba1c else "Not provided"),
        ("Blood Glucose",    f"{glucose} mg/dL" if glucose else "Not provided"),
        ("Blood Pressure",   f"{bp} mmHg (diastolic)" if bp else "Not provided"),
        ("Fasting Insulin",  f"{insulin_val} uU/ml" if insulin_val else "Not provided"),
        ("Hypertension",     "Yes" if patient_data.get("hypertension") else "No"),
        ("Heart Disease",    "Yes" if patient_data.get("heart_disease") else "No"),
    ]

    def _col(rows, lw=38*mm, vw=44*mm):
        col_data = []
        for lbl, val in rows:
            col_data.append([Paragraph(lbl, s["label"]), Paragraph(str(val), s["body_bold"])])
        t = Table(col_data, colWidths=[lw, vw])
        t.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (0, -1), C_SLATE_LITE),
            ("BACKGROUND",    (1, 0), (1, -1), C_WHITE),
            ("GRID",          (0, 0), (-1, -1), 0.4, C_SLATE_BRD),
            ("TOPPADDING",    (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING",   (0, 0), (-1, -1), 7),
            ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ]))
        return t

    outer = Table(
        [[_col(left_rows, 38*mm, 44*mm), _col(right_rows, 38*mm, 44*mm)]],
        colWidths=[85*mm, 85*mm]
    )
    outer.setStyle(TableStyle([
        ("VALIGN",   (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING",  (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("PADDING",  (0, 0), (-1, -1), 2),
    ]))

    # Family history row (full width below)
    fam_row = Table(
        [[Paragraph("Family History", s["label"]), Paragraph(fam_str, s["body_bold"])]],
        colWidths=[38*mm, 132*mm]
    )
    fam_row.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (0, 0), C_SLATE_LITE),
        ("BACKGROUND",    (1, 0), (1, 0), C_WHITE),
        ("GRID",          (0, 0), (-1, -1), 0.4, C_SLATE_BRD),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 7),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ]))

    # Lifestyle snapshot row (full width)
    lifestyle_parts = []
    if patient_data.get("HighBP"):      lifestyle_parts.append("High BP")
    if patient_data.get("HighChol"):     lifestyle_parts.append("High Cholesterol")
    if patient_data.get("Stroke"):       lifestyle_parts.append("Stroke History")
    if patient_data.get("DiffWalk"):     lifestyle_parts.append("Difficulty Walking")
    if patient_data.get("high_sugar_diet"): lifestyle_parts.append("High Sugar Diet")
    if patient_data.get("high_stress"):  lifestyle_parts.append("High Stress")
    if not patient_data.get("PhysActivity"): lifestyle_parts.append("Sedentary")
    if patient_data.get("Fruits"):       lifestyle_parts.append("Eats Fruits")
    if patient_data.get("Veggies"):      lifestyle_parts.append("Eats Vegetables")
    lifestyle_str = ", ".join(lifestyle_parts) if lifestyle_parts else "No risk flags reported"

    life_row = Table(
        [[Paragraph("Lifestyle Flags", s["label"]), Paragraph(lifestyle_str, s["body_bold"])]],
        colWidths=[38*mm, 132*mm]
    )
    life_row.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (0, 0), C_SLATE_LITE),
        ("BACKGROUND",    (1, 0), (1, 0), C_WHITE),
        ("GRID",          (0, 0), (-1, -1), 0.4, C_SLATE_BRD),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 7),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ]))

    # Stack vertically
    wrapper = Table(
        [[outer], [fam_row], [life_row]],
        colWidths=[170*mm]
    )
    wrapper.setStyle(TableStyle([
        ("LEFTPADDING",  (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING",   (0, 0), (-1, -1), 1),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 1),
    ]))
    return wrapper


def _risk_result_block(probability, prediction, s) -> list:
    """Premium risk result: gauge + interpretation side-by-side."""
    is_high  = prediction == 1
    bg       = C_RED_LITE if is_high else C_GREEN_LITE
    brd      = C_RED      if is_high else C_GREEN
    verdict  = "HIGH RISK" if is_high else "LOW RISK"
    msg      = (
        "Diabetes indicators are present in your profile. Immediate lifestyle changes "
        "and a consultation with your physician or endocrinologist are strongly recommended."
        if is_high else
        "No significant diabetes indicators detected. Keep up your healthy habits and "
        "schedule routine check-ups to stay ahead of any future risk."
    )
    icon     = "⚠" if is_high else "✓"
    icon_col = C_RED if is_high else C_GREEN

    verdict_p = ParagraphStyle("vp_dyn",
        fontSize=19, fontName="Helvetica-Bold",
        textColor=C_RED if is_high else C_GREEN, alignment=TA_CENTER, leading=22)
    pct_p = ParagraphStyle("pp_dyn",
        fontSize=34, fontName="Helvetica-Bold",
        textColor=C_RED if is_high else C_GREEN, alignment=TA_CENTER, leading=38)
    icon_p = ParagraphStyle("ip_dyn",
        fontSize=26, fontName="Helvetica-Bold",
        textColor=C_RED if is_high else C_GREEN, alignment=TA_CENTER, leading=30)

    # Left: big gauge
    gauge = RiskGaugeFlowable(probability, prediction, width=80*mm, height=46*mm)

    # Right: verdict + message
    rt_rows = [
        [Paragraph(f"{probability:.1f}%", pct_p)],
        [Paragraph(verdict, verdict_p)],
        [Spacer(1, 3)],
        [Paragraph(msg, s["body"])],
    ]
    rt_tbl = Table(rt_rows, colWidths=[82*mm])
    rt_tbl.setStyle(TableStyle([
        ("ALIGN",   (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",  (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",    (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))

    combo = Table([[gauge, rt_tbl]], colWidths=[84*mm, 86*mm])
    combo.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("BOX",        (0, 0), (-1, -1), 1.5, brd),
        ("VALIGN",     (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",    (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING",   (0, 0), (-1, -1), 4),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 4),
    ]))
    return [combo]


def _risk_scale_table(probability, s) -> list:
    """Three-tier risk scale reference table."""
    rows = [
        [Paragraph("RISK SCALE REFERENCE", ParagraphStyle("rsh",
            fontSize=8, fontName="Helvetica-Bold", textColor=C_WHITE, alignment=TA_CENTER)),
         Paragraph("", s["small"]), Paragraph("", s["small"]), Paragraph("", s["small"])],
        [Paragraph("LOW RISK", ParagraphStyle("low_s", fontSize=8, fontName="Helvetica-Bold", textColor=C_GREEN)),
         Paragraph("0% – 29%", s["small"]),
         Paragraph("No significant indicators. Maintain lifestyle.", s["small"]),
         Paragraph("✓ Your range" if probability < 30 else "", ParagraphStyle("tick_low",
             fontSize=8, fontName="Helvetica-Bold", textColor=C_GREEN, alignment=TA_CENTER))],
        [Paragraph("MODERATE RISK", ParagraphStyle("mod_s", fontSize=8, fontName="Helvetica-Bold", textColor=C_AMBER)),
         Paragraph("30% – 59%", s["small"]),
         Paragraph("Some factors present. Lifestyle changes advised.", s["small"]),
         Paragraph("◄ Your range" if 30 <= probability < 60 else "", ParagraphStyle("tick_mod",
             fontSize=8, fontName="Helvetica-Bold", textColor=C_AMBER, alignment=TA_CENTER))],
        [Paragraph("HIGH RISK", ParagraphStyle("high_s", fontSize=8, fontName="Helvetica-Bold", textColor=C_RED)),
         Paragraph("60% – 100%", s["small"]),
         Paragraph("Significant indicators. Medical consultation required.", s["small"]),
         Paragraph("⚠ Your range" if probability >= 60 else "", ParagraphStyle("tick_high",
             fontSize=8, fontName="Helvetica-Bold", textColor=C_RED, alignment=TA_CENTER))],
    ]
    tbl = Table(rows, colWidths=[38*mm, 22*mm, 80*mm, 28*mm])
    cur_row = 1 if probability < 30 else (2 if probability < 60 else 3)
    cur_bg  = C_GREEN_LITE if probability < 30 else (C_AMBER_LT if probability < 60 else C_RED_LITE)
    tbl.setStyle(TableStyle([
        ("BACKGROUND",     (0, 0), (-1, 0), C_NAVY_MID),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [C_WHITE, C_SLATE_LITE, C_WHITE]),
        ("BACKGROUND",     (0, cur_row), (-1, cur_row), cur_bg),
        ("GRID",           (0, 0), (-1, -1), 0.3, C_SLATE_BRD),
        ("TOPPADDING",     (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING",  (0, 0), (-1, -1), 6),
        ("LEFTPADDING",    (0, 0), (-1, -1), 8),
        ("VALIGN",         (0, 0), (-1, -1), "MIDDLE"),
        ("SPAN",           (0, 0), (-1, 0)),
        ("ALIGN",          (3, 0), (3, -1), "CENTER"),
    ]))
    return [tbl]


def _shap_table(shap_features, s) -> list:
    """Premium SHAP table with solid bar indicator."""
    if not shap_features:
        return []

    headers = [
        Paragraph("Health Factor",  s["table_header"]),
        Paragraph("Your Value",     s["table_header"]),
        Paragraph("Impact Level",   s["table_header"]),
        Paragraph("SHAP Score",     s["table_header"]),
        Paragraph("Effect",         s["table_header"]),
    ]
    data = [headers]

    max_shap = max((f["abs_shap"] for f in shap_features), default=1) or 1

    for feat in shap_features:
        is_pos = feat["direction"] == "positive"
        bar_pct = feat["abs_shap"] / max_shap
        effect_col  = C_RED   if is_pos else C_GREEN
        dir_txt     = "↑ Raises Risk" if is_pos else "↓ Lowers Risk"
        row_bg      = colors.HexColor("#fef2f2") if is_pos else colors.HexColor("#f0fdf4")

        # Compact bar using unicode blocks
        filled_n = max(1, int(bar_pct * 16))
        empty_n  = 16 - filled_n
        bar_p = Paragraph(
            f'<font color="{"#dc2626" if is_pos else "#16a34a"}">{"█" * filled_n}</font>'
            f'<font color="#e2e8f0">{"█" * empty_n}</font>',
            ParagraphStyle("barp", fontSize=7, fontName="Helvetica", leading=10)
        )
        dir_style = ParagraphStyle("ds",
            fontSize=7.5, fontName="Helvetica-Bold",
            textColor=effect_col, leading=10)

        # Impact label
        if bar_pct > 0.66:   impact_lbl, impact_bg = "HIGH",   colors.HexColor("#fee2e2") if is_pos else colors.HexColor("#dcfce7")
        elif bar_pct > 0.33: impact_lbl, impact_bg = "MED",    colors.HexColor("#fef9c3")
        else:                impact_lbl, impact_bg = "LOW",    C_SLATE_LITE

        impact_style = ParagraphStyle("is",
            fontSize=6.5, fontName="Helvetica-Bold",
            textColor=C_NAVY, alignment=TA_CENTER, leading=9)

        data.append([
            Paragraph(feat["feature"], s["small_bold"]),
            Paragraph(feat["value"],   s["small"]),
            bar_p,
            Paragraph(f'{feat["abs_shap"]:.3f}', s["small"]),
            Paragraph(dir_txt, dir_style),
        ])

    tbl = Table(data, colWidths=[40*mm, 28*mm, 46*mm, 22*mm, 32*mm])
    style_cmds = [
        ("BACKGROUND",    (0, 0), (-1, 0), C_NAVY_MID),
        ("GRID",          (0, 0), (-1, -1), 0.3, C_SLATE_BRD),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 7),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN",         (3, 0), (4, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [C_WHITE, C_SLATE_LITE]),
    ]
    # Row-level background based on direction
    for i, feat in enumerate(shap_features):
        bg = colors.HexColor("#fff8f8") if feat["direction"] == "positive" else colors.HexColor("#f8fff8")
        style_cmds.append(("BACKGROUND", (0, i+1), (-1, i+1), bg))

    tbl.setStyle(TableStyle(style_cmds))
    return [tbl]


def _findings_box(shap_features, s) -> list:
    """Key findings summary box."""
    top_risk = [f for f in shap_features if f["direction"] == "positive"][:3]
    top_prot = [f for f in shap_features if f["direction"] == "negative"][:2]
    if not top_risk and not top_prot:
        return []

    rows = []
    if top_risk:
        items_str = "; ".join(
            f'{f["feature"]} ({f["value"]})' for f in top_risk
        )
        rows.append([
            Paragraph("⚠", ParagraphStyle("ic", fontSize=13, leading=16, alignment=TA_CENTER)),
            [Paragraph("Primary Risk Factors", s["body_bold"]),
             Paragraph(items_str + " — these are raising your predicted risk most.", s["small"])]
        ])
    if top_prot:
        items_str = "; ".join(
            f'{f["feature"]} ({f["value"]})' for f in top_prot
        )
        rows.append([
            Paragraph("✓", ParagraphStyle("ic2", fontSize=13, leading=16,
                textColor=C_GREEN, alignment=TA_CENTER)),
            [Paragraph("Protective Factors", s["body_bold"]),
             Paragraph(items_str + " — these are working in your favour.", s["small"])]
        ])

    tbl = Table(rows, colWidths=[12*mm, 156*mm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), C_INDIGO_LT),
        ("BOX",           (0, 0), (-1, -1), 0.8, C_INDIGO),
        ("GRID",          (0, 0), (-1, -1), 0.2, C_SLATE_BRD),
        ("TOPPADDING",    (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING",   (0, 0), (-1, -1), 8),
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
    ]))
    return [tbl]


def _food_grid(items, s, is_avoid=False) -> Table:
    """2-column card grid for food items."""
    bg   = C_RED_LITE        if is_avoid else C_GREEN_LITE
    brd  = C_RED_BRD         if is_avoid else C_GREEN_BRD
    icon_bg = colors.HexColor("#fee2e2") if is_avoid else colors.HexColor("#dcfce7")

    def _card(item):
        inner = Table([
            [Paragraph(item.get("icon","🍽"), ParagraphStyle("fi", fontSize=11, leading=14)),
             [Paragraph(item["item"], s["food_item"]),
              Paragraph(item.get("reason",""), s["food_reason"])]],
        ], colWidths=[10*mm, 68*mm])
        inner.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (0, 0), icon_bg),
            ("BACKGROUND",    (1, 0), (1, 0), bg),
            ("BOX",           (0, 0), (-1, -1), 0.5, brd),
            ("VALIGN",        (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING",    (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING",   (0, 0), (-1, -1), 5),
        ]))
        return inner

    cards = [_card(it) for it in items]
    while len(cards) % 2 != 0:
        cards.append(Spacer(1, 1))

    rows = [[cards[i], cards[i+1]] for i in range(0, len(cards), 2)]
    outer = Table(rows, colWidths=[83*mm, 83*mm], spaceBefore=0)
    outer.setStyle(TableStyle([
        ("VALIGN",   (0, 0), (-1, -1), "TOP"),
        ("PADDING",  (0, 0), (-1, -1), 3),
    ]))
    return outer


def _meal_tips_table(tips, s) -> Table:
    """Meal timing tips as a styled table."""
    rows = []
    for tip in tips:
        rows.append([
            Paragraph(tip.get("icon", "⏱"),
                ParagraphStyle("mtic", fontSize=12, leading=14, alignment=TA_CENTER)),
            [Paragraph(tip["tip"], s["body_bold"]),
             Paragraph(tip.get("detail", ""), s["small"])],
        ])
    tbl = Table(rows, colWidths=[12*mm, 156*mm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), colors.HexColor("#eff6ff")),
        ("BOX",           (0, 0), (-1, -1), 0.8, colors.HexColor("#bfdbfe")),
        ("GRID",          (0, 0), (-1, -1), 0.2, C_SLATE_BRD),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 8),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return tbl


def _weekly_exercise_table(weekly, s) -> Table:
    TYPE_STYLES = {
        "Cardio":      (colors.HexColor("#dbeafe"), C_INDIGO),
        "Strength":    (colors.HexColor("#ede9fe"), colors.HexColor("#7c3aed")),
        "Recovery":    (colors.HexColor("#dcfce7"), C_GREEN),
        "Active Rest": (colors.HexColor("#fef9c3"), C_AMBER),
        "Rest":        (C_SLATE_LITE,               C_SLATE_MID),
    }
    headers = [
        Paragraph("Day",      s["table_header"]),
        Paragraph("",         s["table_header"]),
        Paragraph("Activity & Benefit", s["table_header"]),
        Paragraph("Duration", s["table_header"]),
        Paragraph("Type",     s["table_header"]),
    ]
    data  = [headers]
    bgs   = []
    for day in weekly:
        bg, col = TYPE_STYLES.get(day["type"], (C_SLATE_LITE, C_SLATE_MID))
        bgs.append(bg)
        type_style = ParagraphStyle("ts",
            fontSize=6.5, fontName="Helvetica-Bold",
            textColor=col, alignment=TA_CENTER, leading=9)
        act_para = Paragraph(
            day["activity"] +
            f'<br/><font size="7" color="#64748b">{day.get("benefit","")[:65]}</font>',
            ParagraphStyle("actp", fontSize=8, fontName="Helvetica",
                           textColor=C_SLATE_DARK, leading=11))
        data.append([
            Paragraph(day["day"],  s["small_bold"]),
            Paragraph(day.get("icon","🏃"),
                ParagraphStyle("dico", fontSize=11, leading=14, alignment=TA_CENTER)),
            act_para,
            Paragraph(day["duration"], s["small"]),
            Paragraph(day["type"],     type_style),
        ])
    tbl = Table(data, colWidths=[22*mm, 10*mm, 91*mm, 23*mm, 22*mm])
    cmds = [
        ("BACKGROUND",    (0, 0), (-1, 0), SECTION_COLOURS[4]),
        ("GRID",          (0, 0), (-1, -1), 0.3, C_SLATE_BRD),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 6),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN",         (3, 0), (4, -1), "CENTER"),
    ]
    for i, bg in enumerate(bgs):
        cmds.append(("BACKGROUND", (0, i+1), (-1, i+1), bg))
    tbl.setStyle(TableStyle(cmds))
    return tbl


def _exercise_tips_table(tips, s) -> Table:
    rows = []
    for tip in tips:
        rows.append([
            Paragraph(tip.get("icon","💡"),
                ParagraphStyle("etic", fontSize=11, leading=14, alignment=TA_CENTER)),
            [Paragraph(tip["tip"], s["body_bold"]),
             Paragraph(tip.get("detail",""), s["small"])],
        ])
    tbl = Table(rows, colWidths=[12*mm, 156*mm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), C_AMBER_LT),
        ("BOX",           (0, 0), (-1, -1), 0.8, C_AMBER_BRD),
        ("GRID",          (0, 0), (-1, -1), 0.2, C_SLATE_BRD),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 8),
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
    ]))
    return tbl


def _sub_header(label, colour, s) -> list:
    """A smaller coloured inline sub-section label."""
    tbl = Table([[Paragraph(label, ParagraphStyle("shlbl",
        fontSize=8.5, fontName="Helvetica-Bold",
        textColor=colour, leading=12))]],
        colWidths=[170*mm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1),
            colors.HexColor(_hex_lighten(colour.hexval().lstrip("0x"), 0.85))),
        ("BOX",           (0, 0), (-1, -1), 0.8, colour),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
    ]))
    return [Spacer(1, 3*mm), tbl, Spacer(1, 2*mm)]


def _hex_lighten(hex6, amount):
    """Return a very light tint of a hex colour string (handles 0x... prefixes)."""
    # hexval() may return '0x16a34a' — strip any leading 0x or #
    hex6 = hex6.lstrip("0x").lstrip("#")
    if len(hex6) < 6:
        hex6 = hex6.zfill(6)
    r = int(hex6[0:2], 16)
    g = int(hex6[2:4], 16)
    b = int(hex6[4:6], 16)
    r2 = int(r + (255 - r) * amount)
    g2 = int(g + (255 - g) * amount)
    b2 = int(b + (255 - b) * amount)
    return f"#{r2:02x}{g2:02x}{b2:02x}"


def _ensemble_breakdown_table(prediction_result, s) -> list:
    """Render a per-model probability breakdown table for the 3-model ensemble."""
    prob_c = prediction_result.get("prob_clinical", 0)
    prob_l = prediction_result.get("prob_lifestyle", 0)
    prob_p = prediction_result.get("prob_pima", 0)
    w_c    = prediction_result.get("weight_clinical", 0)
    w_l    = prediction_result.get("weight_lifestyle", 0)
    w_p    = prediction_result.get("weight_pima", 0)
    has_cl = prediction_result.get("has_clinical", False)
    combined = prediction_result.get("probability", 0)

    mode_lbl = "Clinical data provided" if has_cl else "Clinical data not provided"

    headers = [
        Paragraph("Model", s["table_header"]),
        Paragraph("Dataset", s["table_header"]),
        Paragraph("Weight", s["table_header"]),
        Paragraph("Individual Prediction", s["table_header"]),
        Paragraph("Weighted Contribution", s["table_header"]),
    ]

    def _prob_colour(p):
        if p >= 60: return C_RED
        if p >= 30: return C_AMBER
        return C_GREEN

    def _row(name, dataset, weight, prob):
        col = _prob_colour(prob)
        contrib = round(weight * prob, 2)
        ps = ParagraphStyle("ep", fontSize=8, fontName="Helvetica-Bold", textColor=col, alignment=TA_CENTER, leading=11)
        return [
            Paragraph(name, s["small_bold"]),
            Paragraph(dataset, s["small"]),
            Paragraph(f"{weight*100:.0f}%", s["small"]),
            Paragraph(f"{prob:.1f}%", ps),
            Paragraph(f"{contrib:.1f}%", s["small"]),
        ]

    data = [headers]
    data.append(_row("Model 1 - Clinical",  "Diabetes Prediction Dataset", w_c, prob_c))
    data.append(_row("Model 2 - Lifestyle", "BRFSS 2015",                 w_l, prob_l))
    data.append(_row("Model 3 - Biometric", "Pima Indians",               w_p, prob_p))
    # Combined row
    combined_col = _prob_colour(combined)
    combined_ps = ParagraphStyle("cp", fontSize=9, fontName="Helvetica-Bold", textColor=combined_col, alignment=TA_CENTER, leading=12)
    data.append([
        Paragraph("ENSEMBLE", ParagraphStyle("ens", fontSize=8, fontName="Helvetica-Bold", textColor=C_NAVY, leading=11)),
        Paragraph(mode_lbl, s["small"]),
        Paragraph("100%", s["small"]),
        Paragraph("", s["small"]),
        Paragraph(f"{combined:.1f}%", combined_ps),
    ])

    tbl = Table(data, colWidths=[38*mm, 42*mm, 22*mm, 38*mm, 28*mm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), C_NAVY_MID),
        ("BACKGROUND",    (0, -1), (-1, -1), C_SLATE_LITE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -2), [C_WHITE, colors.HexColor("#f8fafc")]),
        ("GRID",          (0, 0), (-1, -1), 0.3, C_SLATE_BRD),
        ("BOX",           (0, -1), (-1, -1), 1, C_NAVY_MID),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 7),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN",         (2, 0), (-1, -1), "CENTER"),
    ]))
    return [tbl]
def generate_pdf_report(
    patient_data: dict,
    prediction_result: dict,
    shap_features: list,
    plan: dict,
    lime_features: list = None,
) -> bytes:
    """
    Generate a premium, clinic-grade PDF report.

    Parameters
    ----------
    patient_data     : raw input fields (age, gender, bmi, etc.)
    prediction_result: {probability, prediction, message}
    shap_features    : list of SHAP dicts from the /predict endpoint
    plan             : diet + exercise plan dict

    Returns bytes (PDF content).
    """
    buffer = io.BytesIO()
    W, H   = A4
    margin = 15*mm

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=margin, rightMargin=margin,
        topMargin=22*mm,    # header bar height for pages 2+
        bottomMargin=18*mm,
        title="AI Diabetes Risk Assessment Report",
        author="AI Diabetes Risk Predictor v2.0",
        subject="Personalised Diabetes Risk Assessment",
    )

    s       = _styles()
    story   = []
    prob    = prediction_result["probability"]
    pred    = prediction_result["prediction"]
    rdate   = datetime.now().strftime("%d %B %Y")
    rtime   = datetime.now().strftime("%H:%M")
    ref_id  = f"DRA-{datetime.now().strftime('%Y%m%d%H%M%S')}"

    # ═══════════════════════════════════════════════════════════
    #  PAGE 1 — Cover elements (via canvas) + Patient Info + Risk
    # ═══════════════════════════════════════════════════════════

    # Reserve space for the cover banner (canvas draws at 62mm from top)
    # Standard header is only 20mm, so add extra 42mm spacer on page 1 only
    story.append(Spacer(1, 42*mm))

    is_high  = pred == 1
    tier_col = C_RED if is_high else C_GREEN
    tier_bg  = C_RED_LITE if is_high else C_GREEN_LITE
    tier_txt = "HIGH RISK" if is_high else "LOW RISK"

    qs_data = [
        [Paragraph("Report ID", s["label"]),
         Paragraph("Date / Time", s["label"]),
         Paragraph("Risk Assessment", s["label"]),
         Paragraph("Model", s["label"])],
        [Paragraph(ref_id, s["small_bold"]),
         Paragraph(f"{rdate}, {rtime}", s["small_bold"]),
         Paragraph(tier_txt, ParagraphStyle("tier_dyn",
             fontSize=8, fontName="Helvetica-Bold",
             textColor=tier_col)),
         Paragraph("3-Model Ensemble v2.0", s["small_bold"])],
    ]
    qs_tbl = Table(qs_data, colWidths=[48*mm, 45*mm, 42*mm, 33*mm])
    qs_tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), C_SLATE_LITE),
        ("BACKGROUND",    (2, 1), (2, 1), tier_bg),
        ("BOX",           (0, 0), (-1, -1), 0.5, C_SLATE_BRD),
        ("GRID",          (0, 0), (-1, -1), 0.3, C_SLATE_BRD),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 8),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(qs_tbl)
    story.append(Spacer(1, 3*mm))

    # ── Section 1: Patient Profile ─────────────────────────────
    story += _section_header(
        "SECTION 1 -- PATIENT PROFILE",
        "Demographic, clinical, and lifestyle metrics entered for assessment",
        s, SECTION_COLOURS[1])
    story.append(_patient_profile_table(patient_data, plan, s))

    # ── Section 2: Risk Assessment ─────────────────────────────
    story += _section_header(
        "SECTION 2 -- RISK ASSESSMENT RESULT",
        f"Predicted diabetes probability: {prob:.1f}%",
        s, SECTION_COLOURS[2])
    story += _risk_result_block(prob, pred, s)
    story.append(Spacer(1, 4*mm))
    story += _risk_scale_table(prob, s)

    # ── Section 3: Ensemble Model Breakdown ────────────────────
    story += _section_header(
        "SECTION 3 -- 3-MODEL ENSEMBLE BREAKDOWN",
        "Individual model predictions and weighted contributions",
        s, colors.HexColor("#0369a1"))
    story.append(Paragraph(
        "Your risk score is computed by combining three independent AI models, each trained on a "
        "different medical dataset. The table below shows each model's individual prediction and "
        "its weighted contribution to the final ensemble score.",
        s["body"]))
    story.append(Spacer(1, 3*mm))
    story += _ensemble_breakdown_table(prediction_result, s)

    # ── Section 4: SHAP Analysis ───────────────────────────────
    story += _section_header(
        "SECTION 4 -- CONTRIBUTING FACTORS (SHAP ANALYSIS)",
        "How each health metric influenced the clinical model prediction",
        s, SECTION_COLOURS[3])
    story.append(Paragraph(
        "The table below ranks every health metric by its influence on Model 1 (Clinical). "
        "Red rows raise your risk; green rows are protective. "
        "The SHAP score (SHapley Additive exPlanations) is a rigorous measure of feature importance.",
        s["body"]))
    story.append(Spacer(1, 3*mm))
    story += _shap_table(shap_features, s)
    story.append(Spacer(1, 4*mm))
    story += _findings_box(shap_features, s)

    # ── Section 4.5: LIME Local Explanation ────────────────────
    if lime_features:
        story += _section_header(
            "SECTION 4.5 -- LIME LOCAL EXPLANATION",
            "Instance-level feature importance via perturbation",
            s, colors.HexColor("#7c3aed"))
        story.append(Paragraph(
            "LIME (Local Interpretable Model-agnostic Explanations) provides a complementary view to SHAP. "
            "It perturbs your specific input to determine which features locally drive the prediction. "
            "Positive weights increase your diabetes risk; negative weights decrease it.",
            s["body"]))
        story.append(Spacer(1, 3*mm))

        lime_headers = [
            Paragraph("Feature", s["table_header"]),
            Paragraph("Rule / Condition", s["table_header"]),
            Paragraph("Direction", s["table_header"]),
            Paragraph("Weight", s["table_header"]),
        ]
        lime_tbl_data = [lime_headers]
        for lf in lime_features:
            direction = lf.get("direction", "positive")
            is_risk = direction == "positive"
            col = C_RED if is_risk else C_GREEN
            dir_text = "↑ Increases Risk" if is_risk else "↓ Decreases Risk"
            dir_ps = ParagraphStyle("lp", fontSize=8, fontName="Helvetica-Bold", textColor=col, leading=11)
            lime_tbl_data.append([
                Paragraph(lf.get("feature", ""), s["small_bold"]),
                Paragraph(lf.get("rule", ""), s["small"]),
                Paragraph(dir_text, dir_ps),
                Paragraph(str(lf.get("weight", 0)), s["small"]),
            ])
        lime_tbl = Table(lime_tbl_data, colWidths=[35*mm, 65*mm, 35*mm, 33*mm])
        lime_tbl.setStyle(TableStyle([
            ("BACKGROUND",     (0, 0), (-1, 0),  colors.HexColor("#6d28d9")),
            ("TEXTCOLOR",      (0, 0), (-1, 0),  C_WHITE),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [C_WHITE, colors.HexColor("#f8fafc")]),
            ("GRID",           (0, 0), (-1, -1), 0.3, C_SLATE_BRD),
            ("TOPPADDING",     (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING",  (0, 0), (-1, -1), 5),
            ("LEFTPADDING",    (0, 0), (-1, -1), 7),
            ("VALIGN",         (0, 0), (-1, -1), "MIDDLE"),
        ]))
        story.append(lime_tbl)
        story.append(Spacer(1, 4*mm))

    # ═══════════════════════════════════════════════════════════
    #  PAGE 2 — Diet Plan
    # ═══════════════════════════════════════════════════════════
    story.append(PageBreak())

    diet     = plan.get("diet", {})
    exercise = plan.get("exercise", {})
    risk_tier = plan.get("risk_tier", "moderate")
    tier_map  = {"high": "High Risk", "moderate": "Moderate Risk", "low": "Low Risk"}
    tier_col2 = {"high": C_RED, "moderate": C_AMBER, "low": C_GREEN}

    story += _section_header(
        "SECTION 5 -- PERSONALISED DIET PLAN",
        f'Risk Tier: {tier_map.get(risk_tier, "Moderate Risk")}  |  Tailored glycaemic-friendly nutrition',
        s, SECTION_COLOURS[4])

    story.append(Paragraph(f'<b>{diet.get("headline","")}</b>', s["body_bold"]))
    story.append(Spacer(1, 2))
    story.append(Paragraph(diet.get("summary",""), s["body"]))
    story.append(Spacer(1, 4*mm))

    # Recommended foods
    story += _sub_header("✅  RECOMMENDED FOODS — Include these regularly", C_GREEN, s)
    story.append(_food_grid(diet.get("eat", []), s, is_avoid=False))
    story.append(Spacer(1, 4*mm))

    # Foods to avoid
    story += _sub_header("🚫  FOODS TO LIMIT OR AVOID — Minimise these", C_RED, s)
    story.append(_food_grid(diet.get("avoid", []), s, is_avoid=True))
    story.append(Spacer(1, 4*mm))

    # Meal timing
    story += _sub_header("⏱  MEAL TIMING GUIDELINES", C_INDIGO, s)
    meal_tips = diet.get("meal_tips", [])
    if meal_tips:
        story.append(_meal_tips_table(meal_tips, s))

    # ═══════════════════════════════════════════════════════════
    #  PAGE 3 — Exercise Plan + Disclaimer
    # ═══════════════════════════════════════════════════════════
    story.append(PageBreak())

    story += _section_header(
        "SECTION 6 -- PERSONALISED EXERCISE PLAN",
        "Evidence-based physical activity schedule for diabetes risk reduction",
        s, SECTION_COLOURS[5])

    story.append(Paragraph(f'<b>{exercise.get("headline","")}</b>', s["body_bold"]))
    story.append(Spacer(1, 2))
    story.append(Paragraph(exercise.get("summary",""), s["body"]))
    story.append(Spacer(1, 4*mm))

    story += _sub_header("📅  7-DAY EXERCISE SCHEDULE", C_GREEN, s)
    weekly = exercise.get("weekly", [])
    if weekly:
        story.append(_weekly_exercise_table(weekly, s))

    story.append(Spacer(1, 4*mm))
    story += _sub_header("💡  EXERCISE TIPS & SAFETY PRECAUTIONS", C_AMBER, s)
    ex_tips = exercise.get("tips", [])
    if ex_tips:
        story.append(_exercise_tips_table(ex_tips, s))

    # ── Medical Disclaimer ────────────────────────────────────
    story.append(Spacer(1, 6*mm))
    story += _section_header(
        "⚕  IMPORTANT MEDICAL DISCLAIMER",
        "Please read carefully before acting on this report",
        s, SECTION_COLOURS["disc"])

    disclaimer_text = (
        "This report has been generated solely by an artificial intelligence model trained on "
        "population-level diabetes data. <b>It does NOT constitute a medical diagnosis, clinical "
        "assessment, or professional medical advice.</b> The predictions and recommendations are "
        "based on statistical patterns and should not replace consultation with a qualified "
        "healthcare professional, physician, or endocrinologist. "
        "If you have concerns about diabetes or any other health condition, please schedule an "
        "appointment with your doctor promptly. "
        "<b>In an emergency, contact your local emergency services immediately.</b>"
    )
    disc_tbl = Table([[Paragraph(disclaimer_text, s["body"])]], colWidths=[170*mm])
    disc_tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), C_RED_LITE),
        ("BOX",           (0, 0), (-1, -1), 1.2, C_RED),
        ("TOPPADDING",    (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("LEFTPADDING",   (0, 0), (-1, -1), 12),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 12),
    ]))
    story.append(disc_tbl)

    # ── Sign-off block ────────────────────────────────────────
    story.append(Spacer(1, 5*mm))
    sign_data = [
        [Paragraph("GENERATED BY",    s["label"]),
         Paragraph("REPORT DATE",     s["label"]),
         Paragraph("REPORT ID",       s["label"]),
         Paragraph("AI MODELS",       s["label"])],
        [Paragraph("AI Diabetes Risk Predictor v2.0", s["small_bold"]),
         Paragraph(rdate,            s["small_bold"]),
         Paragraph(ref_id,           s["small_bold"]),
         Paragraph("Clinical + Lifestyle + Pima", s["small_bold"])],
    ]
    sign_tbl = Table(sign_data, colWidths=[55*mm, 38*mm, 52*mm, 33*mm])
    sign_tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), C_NAVY_MID),
        ("BACKGROUND",    (0, 1), (-1, 1), C_SLATE_LITE),
        ("BOX",           (0, 0), (-1, -1), 0.6, C_SLATE_BRD),
        ("GRID",          (0, 0), (-1, -1), 0.3, C_SLATE_BRD),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 8),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        # Label row text colour override
        ("TEXTCOLOR",     (0, 0), (-1, 0), C_WHITE),
    ]))
    story.append(sign_tbl)

    # ── Build ─────────────────────────────────────────────────
    doc.build(story, onFirstPage=_cover_page, onLaterPages=_header_footer)
    return buffer.getvalue()
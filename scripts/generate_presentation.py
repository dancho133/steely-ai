"""Script to generate a 16:9 presentation slide for STEELY AI."""
import sys
from pathlib import Path
import pptx
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

def create_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)

    # Palette
    c_bg = RGBColor(248, 250, 252)        # #F8FAFC (Slate 50)
    c_header = RGBColor(15, 23, 42)       # #0F172A (Slate 900)
    c_primary = RGBColor(37, 99, 235)     # #2563EB (Blue 600)
    c_card_bg = RGBColor(255, 255, 255)   # #FFFFFF
    c_border = RGBColor(226, 232, 240)    # #E2E8F0 (Slate 200)
    c_text_dark = RGBColor(30, 41, 59)    # #1E293B (Slate 800)
    c_text_muted = RGBColor(100, 116, 139)# #64748B (Slate 500)
    c_badge_bg = RGBColor(239, 246, 255)  # #EFF6FF (Blue 50)
    c_badge_text = RGBColor(29, 78, 216)  # #1D4ED8 (Blue 700)
    c_kpi_bg = RGBColor(241, 245, 249)    # #F1F5F9 (Slate 100)

    # 1. Slide Background
    bg_shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg_shape.fill.solid()
    bg_shape.fill.fore_color.rgb = c_bg
    bg_shape.line.fill.background()

    # 2. Header Area
    # Badge
    badge = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(0.4), Inches(4.5), Inches(0.35))
    badge.fill.solid()
    badge.fill.fore_color.rgb = c_badge_bg
    badge.line.color.rgb = RGBColor(191, 219, 254)
    tf_b = badge.text_frame
    tf_b.word_wrap = True
    p_b = tf_b.paragraphs[0]
    p_b.text = "★ 100% OFFLINE EXECUTIVE MEETING INTELLIGENCE"
    p_b.font.size = Pt(10)
    p_b.font.bold = True
    p_b.font.color.rgb = c_badge_text
    p_b.alignment = PP_ALIGN.CENTER

    # Title
    tb_title = slide.shapes.add_textbox(Inches(0.8), Inches(0.8), Inches(11.733), Inches(0.7))
    tf_t = tb_title.text_frame
    tf_t.word_wrap = True
    p_t = tf_t.paragraphs[0]
    p_t.text = "STEELY AI: Enterprise-Grade Offline Meeting Secretary"
    p_t.font.size = Pt(24)
    p_t.font.bold = True
    p_t.font.color.rgb = c_header

    p_sub = tf_t.add_paragraph()
    p_sub.text = "Local Speech-to-Text • Neural Protocol Structuring • Grounded RAG with Transcript Citations • 6 Native Export Formats"
    p_sub.font.size = Pt(12)
    p_sub.font.color.rgb = c_text_muted

    # 3. Top Metrics KPI Bar (4 Cards)
    kpis = [
        ("8.2x Real-Time", "Whisper large-v3 on CUDA int8_float16 (14.5s / 120s audio)"),
        ("100% Air-Gapped", "Zero external network calls (verified by socket isolation)"),
        ("5+ Languages", "Native multilingual coverage (kk, ru, en, uk, tr, mixed)"),
        ("6 Native Exports", "PDF, Excel XLSX, Markdown, CSV, JSON, iCal ICS"),
    ]
    card_w = Inches(2.78)
    card_gap = Inches(0.2)
    card_top = Inches(1.75)
    card_h = Inches(1.05)

    for i, (title, desc) in enumerate(kpis):
        left = Inches(0.8) + i * (card_w + card_gap)
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, card_top, card_w, card_h)
        card.fill.solid()
        card.fill.fore_color.rgb = c_card_bg
        card.line.color.rgb = c_border
        card.line.width = Pt(1)

        tf = card.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.15)
        tf.margin_top = Inches(0.12)
        tf.margin_right = Inches(0.15)

        p1 = tf.paragraphs[0]
        p1.text = title
        p1.font.size = Pt(15)
        p1.font.bold = True
        p1.font.color.rgb = c_primary

        p2 = tf.add_paragraph()
        p2.text = desc
        p2.font.size = Pt(9.5)
        p2.font.color.rgb = c_text_muted

    # 4. Main 3 Functional Pillars
    pillars = [
        (
            "1. Audio & ASR Pipeline",
            [
                ("Ingestion", "Native support for MP3, WAV, M4A with audio energy silence gating"),
                ("Hardware Acceleration", "CTranslate2 on NVIDIA RTX 3050 (6GB VRAM) in int8_float16"),
                ("Diarization", "Speaker attribution (Speaker 1, Speaker 2) with exact timestamps"),
                ("Low Latency", "Warm model transcription in 14.5s for 2-minute meeting audio")
            ]
        ),
        (
            "2. Verifiable Protocol Extraction",
            [
                ("Constrained Grammar", "Local Ollama Qwen2.5-3B strictly adhering to Pydantic JSON schema"),
                ("Action Items", "Extracts Assignee, Task, normalized ISO-8601 Deadline (YYYY-MM-DD)"),
                ("Decisions & Questions", "Captures agreements & open questions with numeric segment citations"),
                ("Human-in-the-Loop", "Interactive speaker renaming and task editing in web UI")
            ]
        ),
        (
            "3. Grounded RAG & Native Exports",
            [
                ("Hybrid Retrieval", "Reciprocal-rank fusion of lexical TF-IDF + EmbeddingGemma (307M)"),
                ("Citation Grounding", "Every answer cites exact segment IDs and timestamp ranges"),
                ("Zero Hallucination", "Truth-telling refusal: outputs 'В записи нет достаточных данных'"),
                ("6 One-Click Formats", "Export to PDF, Excel, Markdown, CSV, JSON, and Outlook/Google ICS")
            ]
        )
    ]

    col_w = Inches(3.78)
    col_gap = Inches(0.2)
    col_top = Inches(3.05)
    col_h = Inches(3.55)

    for i, (title, items) in enumerate(pillars):
        left = Inches(0.8) + i * (col_w + col_gap)
        panel = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, col_top, col_w, col_h)
        panel.fill.solid()
        panel.fill.fore_color.rgb = c_card_bg
        panel.line.color.rgb = c_border
        panel.line.width = Pt(1)

        tf = panel.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.2)
        tf.margin_top = Inches(0.2)
        tf.margin_right = Inches(0.2)

        # Title
        p_hdr = tf.paragraphs[0]
        p_hdr.text = title
        p_hdr.font.size = Pt(14)
        p_hdr.font.bold = True
        p_hdr.font.color.rgb = c_header

        # Items
        for item_title, item_desc in items:
            p_item = tf.add_paragraph()
            p_item.text = f"• {item_title}: "
            p_item.font.size = Pt(9.5)
            p_item.font.bold = True
            p_item.font.color.rgb = c_text_dark

            # Append description text
            run = p_item.add_run()
            run.text = item_desc
            run.font.bold = False
            run.font.color.rgb = c_text_muted

    # 5. Footer / Technical Baseline
    footer = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(6.75), Inches(11.733), Inches(0.4))
    footer.fill.solid()
    footer.fill.fore_color.rgb = c_kpi_bg
    footer.line.color.rgb = c_border
    tf_f = footer.text_frame
    p_f = tf_f.paragraphs[0]
    p_f.text = "💻 Stack: Python 3.14 + FastAPI + Faster-Whisper large-v3 (CUDA) + Ollama Qwen2.5-3B + EmbeddingGemma | Baseline: Windows 11, RTX 3050 6GB | 100% Offline"
    p_f.font.size = Pt(9)
    p_f.font.color.rgb = c_text_muted
    p_f.alignment = PP_ALIGN.CENTER

    # Save
    out_dir = Path('docs')
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / 'steely_ai_presentation.pptx'
    prs.save(str(out_file))
    print(f"Presentation generated successfully at: {out_file.resolve()} ({out_file.stat().st_size} bytes)")

if __name__ == '__main__':
    create_presentation()

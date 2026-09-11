import csv
import json
import os
from pathlib import Path
from typing import Dict, Any, List, Tuple
from datetime import datetime, timezone
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from core.structurer import MeetingProtocol

_fonts_registered = False
_active_font = 'Helvetica'
_active_font_bold = 'Helvetica-Bold'

def register_unicode_fonts() -> Tuple[str, str]:
    """Registers TrueType Unicode fonts (Arial / Segoe UI / Calibri / DejaVu) to support Cyrillic & Kazakh alphabet (Ә, І, Ң, Ғ, Ү, Ұ, Қ, Ө, һ)."""
    global _fonts_registered, _active_font, _active_font_bold
    if _fonts_registered and _active_font != 'Helvetica':
        return _active_font, _active_font_bold

    windir = os.environ.get('WINDIR', 'C:\\Windows')
    font_candidates = [
        ('Arial', os.path.join(windir, 'Fonts', 'arial.ttf'), os.path.join(windir, 'Fonts', 'arialbd.ttf')),
        ('SegoeUI', os.path.join(windir, 'Fonts', 'segoeui.ttf'), os.path.join(windir, 'Fonts', 'segoeuib.ttf')),
        ('Calibri', os.path.join(windir, 'Fonts', 'calibri.ttf'), os.path.join(windir, 'Fonts', 'calibrib.ttf')),
        ('Times', os.path.join(windir, 'Fonts', 'times.ttf'), os.path.join(windir, 'Fonts', 'timesbd.ttf')),
        ('DejaVuSans', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'),
    ]

    for name, reg_p, bold_p in font_candidates:
        if os.path.exists(reg_p):
            try:
                reg_name = f'{name}-Unicode'
                bold_name = f'{name}-Unicode-Bold'
                if reg_name not in pdfmetrics.getRegisteredFontNames():
                    pdfmetrics.registerFont(TTFont(reg_name, reg_p))
                if os.path.exists(bold_p) and bold_name not in pdfmetrics.getRegisteredFontNames():
                    pdfmetrics.registerFont(TTFont(bold_name, bold_p))
                elif bold_name not in pdfmetrics.getRegisteredFontNames():
                    bold_name = reg_name
                try:
                    registerFontFamily(reg_name, normal=reg_name, bold=bold_name, italic=reg_name, boldItalic=bold_name)
                except Exception:
                    pass
                _active_font = reg_name
                _active_font_bold = bold_name
                _fonts_registered = True
                return _active_font, _active_font_bold
            except Exception:
                continue

    _fonts_registered = True
    return _active_font, _active_font_bold


class MeetingExporter:
    def __init__(self, exports_dir: Path):
        self.exports_dir = exports_dir
        self.exports_dir.mkdir(parents=True, exist_ok=True)

    def export_csv(self, protocol: MeetingProtocol, filename_prefix: str = 'meeting') -> str:
        out_path = self.exports_dir / f'{filename_prefix}_action_items.csv'
        with open(out_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['№', 'Жауапты / Ответственный', 'Тапсырма / Задача', 'Мерзімі / Дедлайн', 'Басымдық / Приоритет'])
            for i, item in enumerate(protocol.action_items, 1):
                writer.writerow([i, item.assignee, item.task, item.deadline, item.priority])
        return str(out_path)

    def export_json(self, protocol: MeetingProtocol, raw_transcript: Dict[str, Any], filename_prefix: str = 'meeting') -> str:
        out_path = self.exports_dir / f'{filename_prefix}_protocol.json'
        data = {
            'protocol': protocol.model_dump(),
            'audio_meta': {
                'duration': raw_transcript.get('duration', 0),
                'language': raw_transcript.get('language', 'unknown'),
                'speedup_ratio': raw_transcript.get('speedup_ratio', 1.0)
            },
            'segments': raw_transcript.get('segments', []),
            'generated_at': datetime.now().isoformat()
        }
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return str(out_path)

    def export_ics(self, protocol: MeetingProtocol, filename_prefix: str = 'meeting') -> str:
        out_path = self.exports_dir / f'{filename_prefix}_calendar.ics'
        lines = [
            'BEGIN:VCALENDAR',
            'VERSION:2.0',
            'PRODID:-//AI Meeting Intelligence//Offline Hackathon//KZ',
            'CALSCALE:GREGORIAN',
            'METHOD:PUBLISH'
        ]
        now_str = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        for i, item in enumerate(protocol.action_items):
            p_val = '1' if item.priority == 'Жоғары' else '5'
            lines.extend([
                'BEGIN:VEVENT',
                f'UID:task-{i}-{now_str}@aimeeting.local',
                f'DTSTAMP:{now_str}',
                f'DTSTART:{now_str}',
                f'SUMMARY:[Тапсырма] {item.task[:50]}',
                f'DESCRIPTION:Жауапты: {item.assignee}\nБасымдық: {item.priority}\nМерзімі: {item.deadline}\n\nТолық тапсырма: {item.task}',
                f'PRIORITY:{p_val}',
                'STATUS:CONFIRMED',
                'END:VEVENT'
            ])
        lines.append('END:VCALENDAR')
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write('\r\n'.join(lines))
        return str(out_path)

    def export_pdf(self, protocol: MeetingProtocol, filename_prefix: str = 'meeting') -> str:
        out_path = self.exports_dir / f'{filename_prefix}_report.pdf'
        doc = SimpleDocTemplate(
            str(out_path),
            pagesize=A4,
            leftMargin=36,
            rightMargin=36,
            topMargin=36,
            bottomMargin=36
        )
        
        font_reg, font_bold = register_unicode_fonts()
        styles = getSampleStyleSheet()

        brand_style = ParagraphStyle(
            'BrandHeader',
            parent=styles['Normal'],
            fontName=font_bold,
            fontSize=8,
            leading=10,
            textColor=colors.HexColor('#0F766E'),
            spaceAfter=2
        )

        title_style = ParagraphStyle(
            'ReportTitle',
            parent=styles['Heading1'],
            fontName=font_bold,
            fontSize=20,
            leading=24,
            textColor=colors.HexColor('#0F172A'),
            spaceAfter=6
        )

        meta_style = ParagraphStyle(
            'MetaSub',
            parent=styles['Normal'],
            fontName=font_reg,
            fontSize=9,
            leading=13,
            textColor=colors.HexColor('#475569'),
            spaceAfter=4
        )

        section_style = ParagraphStyle(
            'SectionHeader',
            parent=styles['Heading2'],
            fontName=font_bold,
            fontSize=12,
            leading=16,
            textColor=colors.HexColor('#0F766E'),
            spaceBefore=10,
            spaceAfter=4
        )

        body_style = ParagraphStyle(
            'BodyDark',
            parent=styles['Normal'],
            fontName=font_reg,
            fontSize=9.5,
            leading=14,
            textColor=colors.HexColor('#1E293B'),
            spaceAfter=4
        )

        table_header_style = ParagraphStyle(
            'TableHdr',
            parent=styles['Normal'],
            fontName=font_bold,
            fontSize=9,
            leading=12,
            textColor=colors.whitesmoke
        )

        table_cell_style = ParagraphStyle(
            'TableCell',
            parent=styles['Normal'],
            fontName=font_reg,
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor('#1E293B')
        )

        elements = []
        elements.append(Paragraph('STEELY AI • AUTONOMOUS MEETING INTELLIGENCE • 100% OFFLINE / CUDA', brand_style))
        elements.append(Paragraph(protocol.title, title_style))
        
        cur_date = datetime.now().strftime('%Y-%m-%d %H:%M')
        elements.append(Paragraph(f'<b>Күні / Дата:</b> {cur_date} &nbsp;|&nbsp; <b>Мәртебесі:</b> Бекітілді (Approved)', meta_style))
        elements.append(HRFlowable(width='100%', thickness=1.5, color=colors.HexColor('#0F766E'), spaceBefore=4, spaceAfter=10))

        # Executive Summary
        elements.append(Paragraph('1. Түйіндеме (Executive Summary)', section_style))
        elements.append(Paragraph(protocol.executive_summary, body_style))
        elements.append(Spacer(1, 6))

        # Decisions
        elements.append(Paragraph('2. Қабылданған шешімдер (Decisions Made)', section_style))
        if protocol.decisions:
            for d in protocol.decisions:
                elements.append(Paragraph(f'• {d}', body_style))
        else:
            elements.append(Paragraph('<i>Шешімдер анықталмады / сөйлеу тіркелмеді.</i>', body_style))
        elements.append(Spacer(1, 6))

        # Agenda / Topics
        elements.append(Paragraph('3. Тақырыптар мен тезистер (Topics & Theses)', section_style))
        if protocol.topics:
            for t in protocol.topics:
                elements.append(Paragraph(f'<b>{t.topic}:</b> {t.thesis}', body_style))
        else:
            elements.append(Paragraph('<i>Тақырыптар анықталмады.</i>', body_style))
        elements.append(Spacer(1, 6))

        # Action Items Table
        elements.append(Paragraph('4. Тапсырмалар кестесі (Action Items)', section_style))
        table_data = [[
            Paragraph('№', table_header_style),
            Paragraph('Жауапты адам', table_header_style),
            Paragraph('Тапсырма', table_header_style),
            Paragraph('Мерзімі', table_header_style),
            Paragraph('Басымдық', table_header_style)
        ]]

        for i, item in enumerate(protocol.action_items, 1):
            p_color = '#EF4444' if item.priority == 'Жоғары' else ('#F59E0B' if item.priority == 'Орташа' else '#10B981')
            priority_p = Paragraph(f'<font color="{p_color}"><b>{item.priority}</b></font>', table_cell_style)
            table_data.append([
                Paragraph(str(i), table_cell_style),
                Paragraph(item.assignee, table_cell_style),
                Paragraph(item.task, table_cell_style),
                Paragraph(item.deadline, table_cell_style),
                priority_p
            ])

        if len(table_data) == 1:
            table_data.append([
                Paragraph('-', table_cell_style),
                Paragraph('-', table_cell_style),
                Paragraph('Тапсырмалар анықталмады / сөйлеу жоқ', table_cell_style),
                Paragraph('-', table_cell_style),
                Paragraph('-', table_cell_style)
            ])

        table = Table(table_data, colWidths=[24, 88, 238, 92, 80])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0F766E')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, -1), font_reg),
            ('FONTNAME', (0, 0), (-1, 0), font_bold),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
            ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#F8FAFC'), colors.HexColor('#FFFFFF')]),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ]))
        elements.append(table)
        elements.append(Spacer(1, 8))

        if protocol.open_questions:
            elements.append(Paragraph('5. Ашық сұрақтар (Open Questions)', section_style))
            for q in protocol.open_questions:
                elements.append(Paragraph(f'• {q}', body_style))

        if protocol.risks_and_blockers:
            elements.append(Paragraph('6. Тәуекелдер мен кедергілер (Risks & Blockers)', section_style))
            for r in protocol.risks_and_blockers:
                elements.append(Paragraph(f'⚠️ {r}', body_style))

        doc.build(elements)
        return str(out_path)

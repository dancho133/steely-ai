import csv
import json
import os
import re
from pathlib import Path
from typing import Dict, Any, List, Tuple
from datetime import datetime, timezone
from xml.sax.saxutils import escape as xml_escape
import xlsxwriter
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


def _display_value(value: Any, fallback: str = 'Не указан') -> str:
    """Return a safe, human-readable export value without inventing data."""
    if hasattr(value, 'text'):
        value = value.text
    if value is None:
        return fallback
    text = str(value).strip()
    return text or fallback


def _csv_safe(value: Any) -> str:
    """Prevent spreadsheet applications from interpreting exported content as a formula."""
    text = _display_value(value)
    if text.lstrip().startswith(('=', '+', '-', '@')):
        return "'" + text
    return text


def _paragraph_text(value: Any) -> str:
    """Escape transcript-derived content before inserting it in ReportLab markup."""
    return xml_escape(_display_value(value))


def _ics_text(value: Any) -> str:
    """Escape RFC 5545 TEXT values."""
    return _display_value(value, '').replace('\\', '\\\\').replace(';', '\\;').replace(',', '\\,').replace('\r\n', '\\n').replace('\n', '\\n').replace('\r', '\\n')


def _iso_due_date(value: Any) -> str | None:
    """Accept only an unambiguous ISO calendar date for calendar export."""
    text = _display_value(value, '')
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', text):
        return None
    try:
        return datetime.strptime(text, '%Y-%m-%d').strftime('%Y%m%d')
    except ValueError:
        return None


def _action_deadline(item: Any) -> str:
    """Prefer the preserved human deadline; fall back to an explicit ISO value."""
    return _display_value(getattr(item, 'deadline_text', None) or getattr(item, 'deadline', None) or getattr(item, 'deadline_iso', None))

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
                writer.writerow([i, _csv_safe(item.assignee), _csv_safe(item.task), _csv_safe(item.deadline), _csv_safe(item.priority)])
        return str(out_path)

    def export_xlsx(self, protocol: MeetingProtocol, raw_transcript: Dict[str, Any], filename_prefix: str = 'meeting') -> str:
        """Export one protocol snapshot to a real Excel workbook without formulas."""
        out_path = self.exports_dir / f'{filename_prefix}_protocol.xlsx'
        workbook = xlsxwriter.Workbook(str(out_path), {'strings_to_formulas': False, 'strings_to_urls': False})
        title_format = workbook.add_format({'bold': True, 'font_size': 16, 'font_color': '#17211F'})
        section_format = workbook.add_format({'bold': True, 'font_color': '#0F766E'})
        header_format = workbook.add_format({'bold': True, 'bg_color': '#0F766E', 'font_color': '#FFFFFF', 'border': 1})
        cell_format = workbook.add_format({'text_wrap': True, 'valign': 'top', 'border': 1})

        overview = workbook.add_worksheet('Обзор')
        overview.set_column('A:A', 24)
        overview.set_column('B:B', 100)
        overview.write('A1', _display_value(protocol.title, 'Протокол встречи'), title_format)
        rows = [
            ('Статус', 'Черновик'),
            ('Резюме', _display_value(protocol.executive_summary)),
            ('Решения', '\n'.join(_display_value(item) for item in protocol.decisions) or 'Не указаны'),
            ('Открытые вопросы', '\n'.join(_display_value(item) for item in protocol.open_questions) or 'Не указаны'),
            ('Риски и блокеры', '\n'.join(_display_value(item) for item in protocol.risks_and_blockers) or 'Не указаны'),
        ]
        for row, (label, value) in enumerate(rows, 2):
            overview.write(row - 1, 0, label, section_format)
            overview.write(row - 1, 1, value, cell_format)
        overview.set_row(2, 70)
        overview.freeze_panes(1, 0)

        actions = workbook.add_worksheet('Задачи')
        action_headers = ['№', 'Ответственный', 'Задача', 'Срок', 'Приоритет']
        for col, header in enumerate(action_headers):
            actions.write(0, col, header, header_format)
        for row, item in enumerate(protocol.action_items, 1):
            values = [row, _display_value(item.assignee), _display_value(item.task), _action_deadline(item), _display_value(item.priority)]
            for col, value in enumerate(values):
                actions.write(row, col, value, cell_format)
        actions.set_column('A:A', 6)
        actions.set_column('B:B', 24)
        actions.set_column('C:C', 56)
        actions.set_column('D:E', 18)
        actions.autofilter(0, 0, max(1, len(protocol.action_items)), len(action_headers) - 1)
        actions.freeze_panes(1, 0)

        transcript = workbook.add_worksheet('Транскрипт')
        transcript_headers = ['ID', 'Начало, сек.', 'Конец, сек.', 'Спикер', 'Текст']
        for col, header in enumerate(transcript_headers):
            transcript.write(0, col, header, header_format)
        for row, segment in enumerate(raw_transcript.get('segments', []), 1):
            values = [segment.get('id', row - 1), segment.get('start', ''), segment.get('end', ''), _display_value(segment.get('speaker')), _display_value(segment.get('text'))]
            for col, value in enumerate(values):
                transcript.write(row, col, value, cell_format)
        transcript.set_column('A:C', 13)
        transcript.set_column('D:D', 22)
        transcript.set_column('E:E', 85)
        transcript.autofilter(0, 0, max(1, len(raw_transcript.get('segments', []))), len(transcript_headers) - 1)
        transcript.freeze_panes(1, 0)
        workbook.close()
        return str(out_path)

    def export_markdown(self, protocol: MeetingProtocol, raw_transcript: Dict[str, Any], filename_prefix: str = 'meeting') -> str:
        """Export a readable protocol with source timestamps for portable review."""
        out_path = self.exports_dir / f'{filename_prefix}_protocol.md'
        lines = [
            f'# {_display_value(protocol.title, "Протокол встречи")}', '', '**Статус:** Черновик', '',
            '## Executive Summary', _display_value(protocol.executive_summary), '', '## Решения',
            *([f'- {_display_value(item)}' for item in protocol.decisions] or ['- Не указаны']), '', '## Темы',
            *([f'- **{_display_value(topic.topic)}:** {_display_value(topic.thesis)}' for topic in protocol.topics] or ['- Не указаны']), '',
            '## Поручения', '| № | Ответственный | Задача | Срок | Приоритет |', '| --- | --- | --- | --- | --- |',
        ]
        for index, item in enumerate(protocol.action_items, 1):
            columns = [_display_value(item.assignee), _display_value(item.task), _action_deadline(item), _display_value(item.priority)]
            lines.append(f'| {index} | ' + ' | '.join(value.replace('|', '\\|').replace('\n', ' ') for value in columns) + ' |')
        if not protocol.action_items:
            lines.append('| — | Не указано | Не указано | Не указано | Не указано |')
        lines.extend(['', '## Открытые вопросы', *([f'- {_display_value(item)}' for item in protocol.open_questions] or ['- Не указаны']), '', '## Риски и блокеры', *([f'- {_display_value(item)}' for item in protocol.risks_and_blockers] or ['- Не указаны']), '', '## Транскрипт'])
        for segment in raw_transcript.get('segments', []):
            start = float(segment.get('start') or 0)
            timestamp = f'{int(start // 60):02d}:{int(start % 60):02d}'
            lines.append(f'- [{timestamp}] **{_display_value(segment.get("speaker"))}:** {_display_value(segment.get("text"))}')
        out_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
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
        has_iso_due = any(_iso_due_date(getattr(item, 'deadline_iso', None) or getattr(item, 'deadline', None)) is not None for item in protocol.action_items)
        for i, item in enumerate(protocol.action_items):
            due_date = _iso_due_date(getattr(item, 'deadline_iso', None) or getattr(item, 'deadline', None))
            if has_iso_due and due_date is None:
                continue
            p_val = '1' if item.priority == 'Жоғары' else '5'
            todo_lines = [
                'BEGIN:VTODO',
                f'UID:task-{i}-{now_str}@aimeeting.local',
                f'DTSTAMP:{now_str}',
            ]
            if due_date:
                todo_lines.append(f'DUE;VALUE=DATE:{due_date}')
            todo_lines.extend([
                f'SUMMARY:[Тапсырма] {_ics_text(item.task)[:150]}',
                f'DESCRIPTION:Жауапты: {_ics_text(item.assignee)}\\nБасымдық: {_ics_text(item.priority)}\\nМерзімі: {_ics_text(_action_deadline(item))}\\n\\nТолық тапсырма: {_ics_text(item.task)}',
                f'PRIORITY:{p_val}',
                'STATUS:NEEDS-ACTION',
                'END:VTODO'
            ])
            lines.extend(todo_lines)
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
        elements.append(Paragraph(_paragraph_text(protocol.title), title_style))
        
        cur_date = datetime.now().strftime('%Y-%m-%d %H:%M')
        elements.append(Paragraph(f'<b>Күні / Дата:</b> {cur_date} &nbsp;|&nbsp; <b>Мәртебесі:</b> Черновик (Draft)', meta_style))
        elements.append(HRFlowable(width='100%', thickness=1.5, color=colors.HexColor('#0F766E'), spaceBefore=4, spaceAfter=10))

        # Executive Summary
        elements.append(Paragraph('1. Түйіндеме (Executive Summary)', section_style))
        elements.append(Paragraph(_paragraph_text(protocol.executive_summary), body_style))
        elements.append(Spacer(1, 6))

        # Decisions
        elements.append(Paragraph('2. Қабылданған шешімдер (Decisions Made)', section_style))
        if protocol.decisions:
            for d in protocol.decisions:
                elements.append(Paragraph(f'• {_paragraph_text(d)}', body_style))
        else:
            elements.append(Paragraph('<i>Шешімдер анықталмады / сөйлеу тіркелмеді.</i>', body_style))
        elements.append(Spacer(1, 6))

        # Agenda / Topics
        elements.append(Paragraph('3. Тақырыптар мен тезистер (Topics & Theses)', section_style))
        if protocol.topics:
            for t in protocol.topics:
                elements.append(Paragraph(f'<b>{_paragraph_text(t.topic)}:</b> {_paragraph_text(t.thesis)}', body_style))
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
            priority_p = Paragraph(f'<font color="{p_color}"><b>{_paragraph_text(item.priority)}</b></font>', table_cell_style)
            table_data.append([
                Paragraph(str(i), table_cell_style),
                Paragraph(_paragraph_text(item.assignee), table_cell_style),
                Paragraph(_paragraph_text(item.task), table_cell_style),
                Paragraph(_paragraph_text(_action_deadline(item)), table_cell_style),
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
                elements.append(Paragraph(f'• {_paragraph_text(q)}', body_style))

        if protocol.risks_and_blockers:
            elements.append(Paragraph('6. Тәуекелдер мен кедергілер (Risks & Blockers)', section_style))
            for r in protocol.risks_and_blockers:
                elements.append(Paragraph(f'⚠️ {_paragraph_text(r)}', body_style))

        doc.build(elements)
        return str(out_path)

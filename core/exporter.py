import csv
import json
from pathlib import Path
from typing import Dict, Any, List
from datetime import datetime, timezone
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from core.structurer import MeetingProtocol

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
        styles = getSampleStyleSheet()

        title_style = ParagraphStyle(
            'ReportTitle',
            parent=styles['Heading1'],
            fontName='Helvetica-Bold',
            fontSize=22,
            leading=26,
            textColor=colors.HexColor('#1E293B'),
            spaceAfter=8
        )
        section_style = ParagraphStyle(
            'SectionHeader',
            parent=styles['Heading2'],
            fontName='Helvetica-Bold',
            fontSize=13,
            leading=16,
            textColor=colors.HexColor('#0F766E'),
            spaceBefore=12,
            spaceAfter=6
        )
        body_style = ParagraphStyle(
            'BodyDark',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=10,
            leading=14,
            textColor=colors.HexColor('#334155'),
            spaceAfter=6
        )

        elements = []
        elements.append(Paragraph(protocol.title, title_style))
        cur_date = datetime.now().strftime('%Y-%m-%d %H:%M')
        elements.append(Paragraph(f'<b>Күні:</b> {cur_date} | <i>100% Offline AI Meeting Intelligence</i>', body_style))
        elements.append(HRFlowable(width='100%', thickness=1.5, color=colors.HexColor('#0F766E'), spaceBefore=6, spaceAfter=12))

        # Executive Summary
        elements.append(Paragraph('1. Түйіндеме (Executive Summary)', section_style))
        elements.append(Paragraph(protocol.executive_summary, body_style))
        elements.append(Spacer(1, 8))

        # Decisions
        elements.append(Paragraph('2. Қабылданған шешімдер (Decisions Made)', section_style))
        if protocol.decisions:
            for d in protocol.decisions:
                elements.append(Paragraph(f'• {d}', body_style))
        else:
            elements.append(Paragraph('<i>Шешімдер анықталмады / сөйлеу тіркелмеді.</i>', body_style))
        elements.append(Spacer(1, 8))

        # Agenda / Topics
        elements.append(Paragraph('3. Тақырыптар мен тезистер (Topics & Theses)', section_style))
        if protocol.topics:
            for t in protocol.topics:
                elements.append(Paragraph(f'<b>{t.topic}:</b> {t.thesis}', body_style))
        else:
            elements.append(Paragraph('<i>Тақырыптар анықталмады.</i>', body_style))
        elements.append(Spacer(1, 8))

        # Action Items Table
        elements.append(Paragraph('4. Тапсырмалар кестесі (Action Items)', section_style))
        table_data = [['№', 'Жауапты адам', 'Тапсырма', 'Мерзімі', 'Басымдық']]
        for i, item in enumerate(protocol.action_items, 1):
            table_data.append([
                str(i),
                Paragraph(item.assignee, body_style),
                Paragraph(item.task, body_style),
                Paragraph(item.deadline, body_style),
                Paragraph(item.priority, body_style)
            ])
        if len(table_data) == 1:
            table_data.append(['-', '-', Paragraph('Тапсырмалар анықталмады / сөйлеу жоқ', body_style), '-', '-'])

        table = Table(table_data, colWidths=[25, 90, 230, 95, 80])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0F766E')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 9),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 6),
            ('TOPPADDING', (0, 0), (-1, 0), 6),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#F8FAFC'), colors.HexColor('#FFFFFF')]),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ]))
        elements.append(table)
        elements.append(Spacer(1, 10))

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

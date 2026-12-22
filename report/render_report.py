"""Build the CENG471 technical report from its manuscript and repository figures."""
import argparse
import re
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


INK = colors.HexColor("#14252F")
MUTED = colors.HexColor("#46606D")
TEAL = colors.HexColor("#16645E")
FAINT = colors.HexColor("#E8F1F2")
RULE = colors.HexColor("#CDDFE1")
STYLES = {
    "title": ParagraphStyle("Title", fontName="Helvetica-Bold", fontSize=34, leading=40, textColor=INK, spaceAfter=20),
    "heading": ParagraphStyle("Heading", fontName="Helvetica-Bold", fontSize=28, leading=32, textColor=INK, spaceAfter=19),
    "sub": ParagraphStyle("Subhead", fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=TEAL, spaceBefore=7, spaceAfter=5),
    "body": ParagraphStyle("Body", fontName="Helvetica", fontSize=11.5, leading=16.2, textColor=INK, spaceAfter=11, allowWidows=0, allowOrphans=0),
    "caption": ParagraphStyle("Caption", fontName="Helvetica", fontSize=9.2, leading=12.9, textColor=MUTED, spaceBefore=5, spaceAfter=11),
    "cell": ParagraphStyle("Cell", fontName="Helvetica", fontSize=9.1, leading=12, textColor=INK),
    "th": ParagraphStyle("Table heading", fontName="Helvetica-Bold", fontSize=9.1, leading=12, textColor=colors.white),
    "code": ParagraphStyle("Command", fontName="Courier", fontSize=8.8, leading=12.8, textColor=TEAL, backColor=FAINT, borderPadding=7, spaceBefore=4, spaceAfter=11),
    "kicker": ParagraphStyle("Kicker", fontName="Helvetica-Bold", fontSize=10, leading=14, textColor=TEAL, spaceAfter=14),
    "ref": ParagraphStyle("Reference", fontName="Helvetica", fontSize=9.4, leading=12.3, textColor=INK, spaceAfter=4),
}


def paragraph(text, name="body"):
    links = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
    text = escape(text)
    text = links.sub(r'<a href="\2" color="#16645E">\1</a>', text)
    text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`([^`]+)`", r'<font name="Courier">\1</font>', text)
    return Paragraph(text, STYLES[name])


def table(lines, width=483):
    rows = [[text.strip() for text in line.strip().strip("|").split("|")] for line in lines]
    if any(len(row) != len(rows[0]) for row in rows):
        raise ValueError(f"Inconsistent columns in {rows[0]}")
    column_count = len(rows[0])
    widths = ([width * .32] + [width * .68 / (column_count-1)] * (column_count-1)
              if column_count >= 3 else [width * .31, width * .69])
    values = [[paragraph(c, "th" if i == 0 else "cell") for c in row] for i, row in enumerate(rows)]
    block = Table(values, colWidths=widths, hAlign="LEFT", repeatRows=1)
    block.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [FAINT, colors.white]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7), ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6), ("LINEBELOW", (0, -1), (-1, -1), .45, RULE),
    ]))
    return block


def figure(repo, raw):
    relative, cap, label = raw.split(" | ", 2)
    path = repo / relative
    with PILImage.open(path) as image:
        width, height = image.size
    scale = min(483 / width, float(cap) / height)
    graphic = Image(str(path), width=width * scale, height=height * scale)
    graphic.hAlign = "CENTER"
    return KeepTogether([graphic, paragraph(label, "caption")])


def flow(manuscript, repo):
    story = []
    for index, block in enumerate(manuscript.strip().split("\n---PAGE---\n")):
        if index:
            story.append(PageBreak())
        lines = iter(block.strip().splitlines())
        for line in lines:
            if not line:
                continue
            if line.startswith("# "):
                story.append(paragraph(line[2:], "title" if index == 0 else "heading"))
            elif line.startswith("## "):
                story.append(paragraph(line[3:], "sub"))
            elif line.startswith("@figure "):
                story.append(figure(repo, line[8:]))
            elif line.startswith("@caption "):
                story.append(paragraph(line[9:], "caption"))
            elif line.startswith("@kicker "):
                story.append(paragraph(line[8:], "kicker"))
            elif line.startswith("@space "):
                story.append(Spacer(1, float(line[7:])))
            elif line.startswith("@code "):
                story.append(paragraph(line[6:], "code"))
            elif line.startswith("@ref "):
                story.append(paragraph(line[5:], "ref"))
            elif line == "@table":
                cells = []
                for row in lines:
                    if row == "@end":
                        break
                    cells.append(row)
                story.extend([table(cells), Spacer(1, 9)])
            else:
                story.append(paragraph(line))
    return story


def furniture(canvas, doc):
    width, height = A4
    if doc.page > 1:
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica", 9)
        canvas.drawString(56, height - 42, "CENG471   /   ADAPTIVE VIDEO STABILIZATION")
        canvas.setStrokeColor(RULE)
        canvas.line(56, height - 50, width - 56, height - 50)
        canvas.line(56, 47, width - 56, 47)
        canvas.drawString(56, 32, "Yusuf Duman   ·   Fall 2026–2027")
        canvas.drawRightString(width - 56, 32, str(doc.page))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Repository directory containing docs figures.")
    parser.add_argument("--output", type=Path, default=Path("ceng471-report.pdf"))
    parser.add_argument("--student-number", help="Include the student number in the local course copy.")
    args = parser.parse_args()
    manuscript = Path(__file__).with_name("ceng471-report.md").read_text(encoding="utf-8")
    if args.student_number:
        student_row = "| Student | Yusuf Duman |"
        manuscript = manuscript.replace(
            student_row, f"{student_row}\n| Student number | {args.student_number} |", 1
        )
    doc = SimpleDocTemplate(str(args.output), pagesize=A4, topMargin=71, bottomMargin=60,
                            leftMargin=50, rightMargin=50,
                            title="Adaptive Video Stabilization Using Image Processing Techniques",
                            author="Yusuf Duman", subject="CENG471 individual course project")
    doc.build(flow(manuscript, args.repo), onFirstPage=furniture, onLaterPages=furniture)


if __name__ == "__main__":
    main()

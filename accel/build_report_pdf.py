"""Render accel/REPORT.md (with embedded figures and crisp Chinese typography) to a styled A4 PDF."""

import re
import sys
from pathlib import Path

import markdown
import weasyprint


CSS = """
@page {
    size: A4;
    margin: 13.5mm 12.5mm 14mm 12.5mm;
    @bottom-center {
        content: "Self Forcing 全栈加速与保质研究报告 (B300 · 16条对齐提示词)  —  第 " counter(page) " / " counter(pages) " 页";
        font-family: "Noto Sans CJK SC", "Noto Sans SC", "DejaVu Sans", sans-serif;
        font-size: 7.8pt;
        color: #64748b;
    }
}

body {
    font-family: "Noto Sans CJK SC", "Noto Sans SC", "WenQuanYi Micro Hei", "DejaVu Sans", sans-serif;
    font-size: 9.0pt;
    line-height: 1.50;
    color: #1e293b;
    max-width: 100%;
}

h1 {
    font-size: 16.8pt;
    line-height: 1.28;
    color: #0f172a;
    border-bottom: 2.2px solid #0d9488;
    padding-bottom: 6pt;
    margin-top: 0;
    margin-bottom: 9pt;
}

h2 {
    font-size: 12.2pt;
    color: #0f172a;
    border-left: 4px solid #0d9488;
    padding-left: 8pt;
    margin-top: 10pt;
    margin-bottom: 5pt;
    page-break-after: avoid;
}

h3, h4 {
    font-size: 10.2pt;
    color: #0f4c5c;
    margin-top: 10pt;
    margin-bottom: 4pt;
    page-break-after: avoid;
}

p {
    margin-top: 0;
    margin-bottom: 6pt;
    text-align: justify;
}

blockquote {
    background: #f0fdfa;
    border-left: 3.5px solid #0d9488;
    margin: 7pt 0 9pt 0;
    padding: 6.5pt 10pt;
    color: #1e293b;
    font-size: 8.9pt;
    border-radius: 0 4px 4px 0;
}

blockquote p:last-child {
    margin-bottom: 0;
}

ul, ol {
    margin-top: 2pt;
    margin-bottom: 5pt;
    padding-left: 16pt;
}

li {
    margin-bottom: 1.8pt;
}

code {
    font-family: "DejaVu Sans Mono", monospace;
    font-size: 8.0pt;
    background: #f1f5f9;
    color: #0f172a;
    padding: 0.8pt 3pt;
    border-radius: 3px;
}

table {
    width: 100%;
    border-collapse: collapse;
    margin: 7pt 0 9pt 0;
    font-size: 7.3pt;
    line-height: 1.35;
    table-layout: auto;
    page-break-inside: avoid;
}

th {
    background: #0f172a;
    color: #ffffff;
    font-weight: 600;
    padding: 4.5pt 3.5pt;
    text-align: center;
    border: 0.5pt solid #334155;
}

th:first-child {
    text-align: left;
}

td {
    padding: 3.8pt 3.5pt;
    border: 0.5pt solid #cbd5e1;
    vertical-align: middle;
    text-align: center;
}

td:first-child {
    text-align: left;
}

tr:nth-child(even) td {
    background: #f8fafc;
}

figure {
    margin: 7pt 0 9pt 0;
    text-align: center;
    page-break-inside: avoid;
}

img {
    max-width: 100%;
    max-height: 102mm;
    width: auto;
    height: auto;
    border: 0.5pt solid #e2e8f0;
    border-radius: 3px;
    display: block;
    margin: 0 auto;
}

figcaption {
    font-size: 8.2pt;
    color: #475569;
    margin-top: 3.5pt;
    text-align: center;
}

hr {
    border: none;
    border-top: 1px solid #cbd5e1;
    margin: 10pt 0;
}

a {
    color: #0369a1;
    text-decoration: none;
}

.math-var {
    font-family: "DejaVu Serif", Georgia, serif;
    font-style: italic;
}
"""


def convert_inline_latex(text: str) -> str:
    """Convert inline LaTeX $...$ expressions into clean HTML typography."""

    def repl(match):
        expr = match.group(1).strip()
        expr = expr.replace(r"\sigma", "&sigma;")
        expr = expr.replace(r"\times", "&times;")
        expr = expr.replace(r"\to", " &rarr; ")
        expr = expr.replace(r"\Delta", "&Delta;")
        expr = expr.replace(r"\le", "&le;")
        expr = expr.replace(r"\ge", "&ge;")
        expr = re.sub(r"10\^\{([^}]+)\}", r"10<sup>\1</sup>", expr)
        expr = re.sub(r"\b([A-Za-z])\b", r'<span class="math-var">\1</span>', expr)
        return expr

    return re.sub(r"\$([^$\n]+)\$", repl, text)


def wrap_images_in_figures(html: str) -> str:
    pattern = re.compile(r'<p>\s*(<img[^>]*alt="([^"]*)"[^>]*>)\s*</p>')

    def repl(m):
        img_tag, alt = m.group(1), m.group(2).strip()
        if alt:
            return f"<figure>{img_tag}<figcaption>{alt}</figcaption></figure>"
        return f"<figure>{img_tag}</figure>"

    return pattern.sub(repl, html)


def main():
    md_path = Path(sys.argv[1]).resolve()
    pdf_path = Path(sys.argv[2]).resolve()

    raw_md = md_path.read_text(encoding="utf-8")
    # Strip file:// links for clean PDF rendering
    raw_md = re.sub(r"\[(`[^`]+`)\]\(file://[^)]+\)", r"\1", raw_md)
    cleaned_md = convert_inline_latex(raw_md)
    body_html = markdown.markdown(
        cleaned_md,
        extensions=["tables", "fenced_code", "sane_lists"],
    )
    body_html = wrap_images_in_figures(body_html)

    full_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<style>{CSS}</style>
</head>
<body>
{body_html}
</body>
</html>"""

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    weasyprint.HTML(string=full_html, base_url=str(md_path.parent)).write_pdf(str(pdf_path))
    print(f"Rendered PDF: {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()

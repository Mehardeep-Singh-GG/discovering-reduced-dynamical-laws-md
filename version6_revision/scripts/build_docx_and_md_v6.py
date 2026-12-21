#!/usr/bin/env python3
"""
version6_revision/scripts/build_docx_and_md_v6.py
=================================================
Generates:
  1. MANUSCRIPT_JMM_V6.docx (clean revised manuscript with embedded Fig1-Fig8 PNGs)
  2. RESPONSE_TO_REVIEWERS_JMM_V6.md & RESPONSE_TO_REVIEWERS_JMM_V6.docx
"""
import os
import re
import subprocess
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
V6_DIR = os.path.join(ROOT, 'manuscripts', 'JMM_REVISION_V6')

NAVY = RGBColor(0x00, 0x2F, 0x6C)
CHARCOAL = RGBColor(0x1A, 0x20, 0x2C)
GRAY = RGBColor(0x4A, 0x55, 0x68)


def strip_tex(s):
    s = re.sub(r'\\textcolor\{[^}]+\}\{([^}]*)\}', r'\1', s)
    s = re.sub(r'\\textbf\{([^}]*)\}', r'\1', s)
    s = re.sub(r'\\textit\{([^}]*)\}', r'\1', s)
    s = re.sub(r'\\emph\{([^}]*)\}', r'\1', s)
    s = re.sub(r'\\texttt\{([^}]*)\}', r'\1', s)
    s = re.sub(r'\\mbox\{([^}]*)\}', r'\1', s)
    s = re.sub(r'\\textsuperscript\{([^}]*)\}', r'\1', s)
    s = re.sub(r'\\text\{([^}]*)\}', r'\1', s)
    s = re.sub(r'\\mathrm\{([^}]*)\}', r'\1', s)
    s = re.sub(r'\\url\{([^}]*)\}', r'\1', s)
    s = re.sub(r'\\href\{[^}]*\}\{([^}]*)\}', r'\1', s)
    s = s.replace(r'\allowbreak', '').replace(r'\ ', ' ').replace(r'\%', '%').replace(r'\_', '_')
    s = s.replace(r'\times', '×').replace(r'\pm', '±').replace(r'\le', '≤').replace(r'\ge', '≥')
    s = s.replace(r'\ne', '≠').replace(r'\to', '→').replace(r'\leftrightarrow', '↔').replace(r'\equiv', '≡')
    s = s.replace(r'\alpha', 'α').replace(r'\beta', 'β').replace(r'\gamma', 'γ').replace(r'\tau', 'τ')
    s = s.replace(r'\phi', 'φ').replace(r'\psi', 'ψ').replace(r'\theta', 'θ').replace(r'\mu', 'μ')
    s = s.replace(r'\Delta', 'Δ').replace(r'\Omega', 'Ω').replace(r'\Sigma', 'Σ').replace(r'\lambda', 'λ')
    s = s.replace(r'\bar{R}', 'R̄').replace(r'\bar{D}', 'D̄').replace(r'\bar{k}', 'k̄')
    s = s.replace(r'\dot{S}', 'Ṡ').replace(r'\mathbb{T}', 'T').replace(r'\mathcal{O}', 'O')
    s = s.replace(r'\Tr', 'Tr').replace(r'\diag', 'diag')
    s = s.replace('--', '–').replace('$', '').replace('\\', '')
    s = re.sub(r'\{|\}', '', s)
    return re.sub(r'\s+', ' ', s).strip()


def build_manuscript_docx():
    tex = open(os.path.join(V6_DIR, 'MANUSCRIPT_JMM_V6.tex'), encoding='utf-8').read()
    doc = Document()
    style = doc.styles['Normal']
    style.font.name = 'Arial'
    style.font.size = Pt(9.5)
    style.font.color.rgb = CHARCOAL

    p = doc.add_paragraph()
    r = p.add_run('ORIGINAL PAPER  |  JOURNAL OF MOLECULAR MODELING')
    r.bold = True; r.font.size = Pt(8.5); r.font.color.rgb = RGBColor(0xC5, 0x30, 0x30)

    t = doc.add_paragraph()
    rt = t.add_run('Scalable Contact-Gated Stochastic Operators for Macromolecular Backbone Dynamics in Explicit Solvent')
    rt.bold = True; rt.font.size = Pt(15); rt.font.color.rgb = NAVY

    au = doc.add_paragraph('Mehardeep Singhᵃ,* and Gurarpit Singhᵇ')
    au.runs[0].bold = True
    af = doc.add_paragraph('ᵃSri Chaitanya Educational Institutions, Chandigarh, India   ᵇVivekananda Institute of Professional Studies (VIPS), GGSIPU, Delhi, India   *Correspondence: mehardeep.sim@gmail.com')
    af.runs[0].font.size = Pt(8.5); af.runs[0].font.color.rgb = GRAY

    abs_txt = open(os.path.join(V6_DIR, 'SNAPP_PORTAL_ABSTRACT_ASCII.txt'), encoding='utf-8').read().strip()
    h = doc.add_heading('Abstract', level=2)
    h.runs[0].font.color.rgb = NAVY
    for blk in abs_txt.split('\n\n'):
        lines = blk.strip().split('\n', 1)
        if len(lines) == 2:
            pa = doc.add_paragraph()
            rl = pa.add_run(lines[0] + '  ')
            rl.bold = True
            pa.add_run(lines[1])

    body = tex.split(r'\section*{\MakeUppercase{Introduction}}', 1)[1].split(r'\end{document}')[0]
    body = r'\section*{\MakeUppercase{Introduction}}' + '\n' + body

    chunks = re.split(r'(\\begin\{figure\*\}.*?\\end\{figure\*\}|\\begin\{table\*\}.*?\\end\{table\*\}|\\section\*\{[^}]+\}|\\subsection\*\{[^}]+\})', body, flags=re.S)
    for ch in chunks:
        s = ch.strip()
        if not s:
            continue
        if s.startswith(r'\section*'):
            m = re.search(r'\\MakeUppercase\{([^}]+)\}', s)
            hd = doc.add_heading(m.group(1) if m else strip_tex(s), level=1)
            for run in hd.runs: run.font.color.rgb = NAVY
        elif s.startswith(r'\subsection*'):
            title = re.sub(r'\\subsection\*\{|\}$', '', s)
            hd = doc.add_heading(strip_tex(title), level=2)
            for run in hd.runs: run.font.color.rgb = CHARCOAL
        elif s.startswith(r'\begin{figure*}'):
            im_m = re.search(r'\\includegraphics\[[^\]]*\]\{(Fig\d+\.pdf)\}', s)
            cap_m = re.search(r'\\caption\*\{(.*?)\}\s*(?:\\vspace|\\end)', s, flags=re.S)
            if im_m:
                png = os.path.join(V6_DIR, im_m.group(1).replace('.pdf', '.png'))
                if os.path.exists(png):
                    pic_p = doc.add_paragraph()
                    pic_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    pic_p.add_run().add_picture(png, width=Inches(6.4))
            if cap_m:
                cp = doc.add_paragraph(strip_tex(cap_m.group(1)))
                cp.runs[0].font.size = Pt(8); cp.runs[0].font.color.rgb = GRAY
        elif s.startswith(r'\begin{table*}'):
            cap_m = re.search(r'\\caption\*\{(.*?)\}\s*\\vspace', s, flags=re.S)
            if cap_m:
                cp = doc.add_paragraph(strip_tex(cap_m.group(1)))
                cp.runs[0].bold = True; cp.runs[0].font.size = Pt(8.5); cp.runs[0].font.color.rgb = NAVY
            tab_m = re.search(r'\\begin\{tabular\}.*?\n(.*?)\\end\{tabular\}', s, flags=re.S)
            if tab_m:
                raw_rows = [r.strip() for r in tab_m.group(1).split(r'\\') if '&' in r and not r.strip().startswith((r'\toprule', r'\bottomrule', r'\midrule'))]
                cleaned_rows = [[strip_tex(c) for c in row.replace(r'\midrule', '').replace(r'\toprule', '').split('&')] for row in raw_rows]
                if cleaned_rows:
                    ncols = max(len(r) for r in cleaned_rows)
                    tbl = doc.add_table(rows=len(cleaned_rows), cols=ncols)
                    tbl.style = 'Light Grid Accent 1'
                    for ri, row in enumerate(cleaned_rows):
                        for ci, val in enumerate(row[:ncols]):
                            cell = tbl.cell(ri, ci)
                            cell.text = val
                            for p_ in cell.paragraphs:
                                for r_ in p_.runs:
                                    r_.font.size = Pt(6.8)
                                    if ri == 0: r_.bold = True
        else:
            for para in re.split(r'\n\s*\n', s):
                ps = para.strip()
                if not ps or ps.startswith((r'\begin{enumerate}', r'\end{enumerate}', r'{\fontsize', '}')):
                    continue
                if r'\item ' in ps:
                    for it in ps.split(r'\item '):
                        it = strip_tex(it)
                        if it:
                            doc.add_paragraph(it, style='List Bullet')
                else:
                    clean_p = strip_tex(ps)
                    if clean_p:
                        doc.add_paragraph(clean_p)

    out_docx = os.path.join(V6_DIR, 'MANUSCRIPT_JMM_V6.docx')
    doc.save(out_docx)
    print(f"Saved clean DOCX -> {out_docx}")


def build_response_md_and_docx():
    tex_path = os.path.join(V6_DIR, 'RESPONSE_TO_REVIEWERS_JMM_V6.tex')
    md_path = os.path.join(V6_DIR, 'RESPONSE_TO_REVIEWERS_JMM_V6.md')
    docx_path = os.path.join(V6_DIR, 'RESPONSE_TO_REVIEWERS_JMM_V6.docx')
    subprocess.run(['/opt/homebrew/bin/pandoc', tex_path, '-o', md_path], check=True)
    subprocess.run(['/opt/homebrew/bin/pandoc', tex_path, '-o', docx_path], check=True)
    print(f"Saved response MD & DOCX -> {md_path}, {docx_path}")


if __name__ == '__main__':
    build_manuscript_docx()
    build_response_md_and_docx()

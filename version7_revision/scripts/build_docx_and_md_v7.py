#!/usr/bin/env python3
"""
version7_revision/scripts/build_docx_and_md_v7.py
=================================================
Publication-grade Word (.docx) generator using Pandoc 3.14 (native Microsoft
Word OMML equations) + python-docx/lxml styling.

Generates:
  1. MANUSCRIPT_JMM_V7.docx  (clean revised manuscript with native OMML math,
                              complete Table 1 [12x12] & Table 2 [7x7] + notes,
                              all 8 embedded Fig1..Fig8 PNGs + captions,
                              and all 72 Unicode-accented references)
  2. RESPONSE_TO_REVIEWERS_JMM_V7.md & RESPONSE_TO_REVIEWERS_JMM_V7.docx
"""
import os
import re
import subprocess
import tempfile
from copy import deepcopy

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
V7_DIR = os.path.join(ROOT, 'manuscripts', 'JMM_REVISION_V7')
PANDOC = '/opt/homebrew/bin/pandoc'

NAVY_HEX = '002F6C'
CRIMSON_HEX = 'C53030'
DARKGRAY_HEX = '4A5568'
CHARCOAL_HEX = '1A202C'
BORDER_HEX = 'CBD5E1'
ALT_ROW_HEX = 'F8FAFC'

NAVY = RGBColor(0x00, 0x2F, 0x6C)
CRIMSON = RGBColor(0xC5, 0x30, 0x30)
DARKGRAY = RGBColor(0x4A, 0x55, 0x68)
CHARCOAL = RGBColor(0x1A, 0x20, 0x2C)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


# ---------------------------------------------------------------------------
# XML Helpers
# ---------------------------------------------------------------------------
def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn('w:shd')):
        tcPr.remove(old)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=36, bottom=36, left=48, right=48):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn('w:tcMar')):
        tcPr.remove(old)
    tcMar = OxmlElement('w:tcMar')
    for side, val in (('top', top), ('bottom', bottom), ('left', left), ('right', right)):
        node = OxmlElement(f'w:{side}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)


def set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn('w:tcBorders')):
        tcPr.remove(old)
    tcBorders = OxmlElement('w:tcBorders')
    for side, spec in (('top', top), ('bottom', bottom), ('left', left), ('right', right)):
        el = OxmlElement(f'w:{side}')
        if spec is None:
            el.set(qn('w:val'), 'none')
        else:
            sz, color = spec
            el.set(qn('w:val'), 'single')
            el.set(qn('w:sz'), str(sz))
            el.set(qn('w:space'), '0')
            el.set(qn('w:color'), color)
        tcBorders.append(el)
    tcPr.append(tcBorders)


def set_table_borders_none(table):
    tblPr = table._tbl.tblPr
    for old in tblPr.findall(qn('w:tblBorders')):
        tblPr.remove(old)
    tblBorders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(tblBorders)


def set_table_width_inches(table, total_in, col_fracs):
    tblPr = table._tbl.tblPr
    for old in tblPr.findall(qn('w:tblW')):
        tblPr.remove(old)
    total_dxa = int(round(total_in * 1440))
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total_dxa}" w:type="dxa"/>'))
    for old in tblPr.findall(qn('w:tblLayout')):
        tblPr.remove(old)
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))

    tblGrid = table._tbl.tblGrid
    if tblGrid is not None:
        for child in list(tblGrid):
            tblGrid.remove(child)
        for frac in col_fracs:
            w = int(round(total_dxa * frac))
            gc = OxmlElement('w:gridCol')
            gc.set(qn('w:w'), str(w))
            tblGrid.append(gc)

    for row in table.rows:
        for ci, frac in enumerate(col_fracs):
            if ci >= len(row.cells):
                break
            tcPr = row.cells[ci]._tc.get_or_add_tcPr()
            for old in tcPr.findall(qn('w:tcW')):
                tcPr.remove(old)
            w = int(round(total_dxa * frac))
            tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{w}" w:type="dxa"/>'))


def set_row_flag(row, tag_name):
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn(tag_name)) is None:
        trPr.append(OxmlElement(tag_name))


def set_para_shading_and_borders(para, fill_hex=None, top=None, bottom=None):
    pPr = para._p.get_or_add_pPr()
    if fill_hex:
        for old in pPr.findall(qn('w:shd')):
            pPr.remove(old)
        pPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>'))
    if top is not None or bottom is not None:
        for old in pPr.findall(qn('w:pBdr')):
            pPr.remove(old)
        pBdr = OxmlElement('w:pBdr')
        for side, spec in (('top', top), ('bottom', bottom)):
            if spec is not None:
                sz, color, space = spec
                el = OxmlElement(f'w:{side}')
                el.set(qn('w:val'), 'single')
                el.set(qn('w:sz'), str(sz))
                el.set(qn('w:space'), str(space))
                el.set(qn('w:color'), color)
                pBdr.append(el)
        pPr.append(pBdr)


def add_page_number_field(paragraph):
    run = paragraph.add_run()
    run.font.name = 'Calibri'
    run.font.size = Pt(8.5)
    run.font.color.rgb = DARKGRAY
    fldChar1 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
    instrText = parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE </w:instrText>')
    fldChar2 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>')
    fldChar3 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def set_doc_margins_and_headers(doc, header_left='Singh & Singh', header_right='Journal of Molecular Modeling',
                                lr_in=0.72, tb_in=0.72):
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.left_margin = Inches(lr_in)
    sec.right_margin = Inches(lr_in)
    sec.top_margin = Inches(tb_in)
    sec.bottom_margin = Inches(tb_in)
    sec.header_distance = Inches(0.32)
    sec.footer_distance = Inches(0.32)
    sec.different_first_page_header_footer = True

    # Running header (pages 2+)
    hdr = sec.header
    hdr.is_linked_to_previous = False
    hp = hdr.paragraphs[0]
    hp.paragraph_format.space_after = Pt(2)
    r1 = hp.add_run(header_left)
    r1.font.name = 'Calibri'; r1.font.size = Pt(8.0); r1.font.bold = True; r1.font.color.rgb = DARKGRAY
    r_tab = hp.add_run('\t')
    r2 = hp.add_run(header_right)
    r2.font.name = 'Calibri'; r2.font.size = Pt(8.0); r2.font.bold = True; r2.font.color.rgb = DARKGRAY
    pPr = hp._p.get_or_add_pPr()
    tab_pos = int(round((8.5 - 2 * lr_in) * 1440))
    for old in pPr.findall(qn('w:tabs')):
        pPr.remove(old)
    pPr.append(parse_xml(f'<w:tabs {nsdecls("w")}><w:tab w:val="right" w:pos="{tab_pos}"/></w:tabs>'))
    set_para_shading_and_borders(hp, bottom=(4, BORDER_HEX, 3))

    # Running footer (pages 2+) & first page footer
    for ftr in (sec.footer, sec.first_page_footer):
        ftr.is_linked_to_previous = False
        fp = ftr.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_page_number_field(fp)


def create_reference_docx(path):
    doc = Document()
    set_doc_margins_and_headers(doc, lr_in=0.72, tb_in=0.72)

    normal = doc.styles['Normal']
    normal.font.name = 'Calibri'
    normal.font.size = Pt(9.5)
    normal.font.color.rgb = CHARCOAL
    normal.paragraph_format.line_spacing = 1.13
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.space_before = Pt(0)

    for lvl, sz, col, ital, sp_b, sp_a in (
        ('Heading 1', 11.5, NAVY, False, 10, 3),
        ('Heading 2', 10.0, CHARCOAL, True, 7, 2),
        ('Heading 3', 9.5, NAVY, False, 5, 1.5),
    ):
        if lvl in doc.styles:
            st = doc.styles[lvl]
            st.font.name = 'Calibri'
            st.font.size = Pt(sz)
            st.font.bold = True
            st.font.italic = ital
            st.font.color.rgb = col
            st.paragraph_format.space_before = Pt(sp_b)
            st.paragraph_format.space_after = Pt(sp_a)
            st.paragraph_format.keep_with_next = True

    doc.save(path)


# ---------------------------------------------------------------------------
# Balanced-brace helpers for safe LaTeX unwrapping
# ---------------------------------------------------------------------------
def extract_braced(s, start_idx):
    """Given s[start_idx] == '{', return (inner_content, end_idx_after_closing_brace)."""
    assert s[start_idx] == '{'
    depth = 0
    i = start_idx
    while i < len(s):
        if s[i] == '\\' and i + 1 < len(s):
            i += 2
            continue
        if s[i] == '{':
            depth += 1
        elif s[i] == '}':
            depth -= 1
            if depth == 0:
                return s[start_idx + 1:i], i + 1
        i += 1
    raise ValueError(f'Unclosed brace starting at {start_idx}')


def unwrap_command(s, cmd):
    """Replace \\cmd{content} with content, respecting nested braces."""
    token = f'\\{cmd}{{'
    out = []
    pos = 0
    while True:
        idx = s.find(token, pos)
        if idx == -1:
            out.append(s[pos:])
            break
        out.append(s[pos:idx])
        inner, end_idx = extract_braced(s, idx + len(token) - 1)
        out.append(inner)
        pos = end_idx
    return ''.join(out)


def unwrap_textcolor(s):
    """Replace \\textcolor{color}{content} with content."""
    token = '\\textcolor{'
    out = []
    pos = 0
    while True:
        idx = s.find(token, pos)
        if idx == -1:
            out.append(s[pos:])
            break
        out.append(s[pos:idx])
        _, after_col = extract_braced(s, idx + len(token) - 1)
        if after_col < len(s) and s[after_col] == '{':
            inner, end_idx = extract_braced(s, after_col)
            out.append(inner)
            pos = end_idx
        else:
            out.append(s[idx:after_col])
            pos = after_col
    return ''.join(out)


def extract_cmd_content(s, cmd_prefix):
    """Find first occurrence of cmd_prefix{...} and return inner string."""
    idx = s.find(cmd_prefix)
    if idx == -1:
        return ''
    b_idx = idx + len(cmd_prefix) - 1
    inner, _ = extract_braced(s, b_idx)
    return inner


def unwrap_resizebox(s):
    """Replace \\resizebox{w}{h}{content} with content."""
    token = '\\resizebox{'
    out = []
    pos = 0
    while True:
        idx = s.find(token, pos)
        if idx == -1:
            out.append(s[pos:])
            break
        out.append(s[pos:idx])
        _, after_w = extract_braced(s, idx + len(token) - 1)
        _, after_h = extract_braced(s, after_w)
        inner, end_idx = extract_braced(s, after_h)
        out.append(inner)
        pos = end_idx
    return ''.join(out)


# ---------------------------------------------------------------------------
# Manuscript LaTeX -> Clean Pandoc LaTeX
# ---------------------------------------------------------------------------
TITLE_CASE_MAP = {
    'Introduction': 'Introduction',
    'Methods': 'Methods',
    'Results': 'Results',
    'Discussion': 'Discussion',
    'Acknowledgments': 'Acknowledgments',
    'References': 'References',
    'Statements and Declarations': 'Statements and Declarations',
}


def convert_figure_block(block):
    im_m = re.search(r'\\includegraphics\[[^\]]*\]\{(Fig\d+)\.pdf\}', block)
    cap_inner = extract_cmd_content(block, '\\caption*{')
    png_path = os.path.join(V7_DIR, f"{im_m.group(1)}.png") if im_m else ''
    parts = ['']
    if png_path and os.path.exists(png_path):
        parts.append(f'[[IMG_START]]\n\\includegraphics[width=6.5in]{{{png_path}}}\n[[IMG_END]]')
    if cap_inner:
        parts.append(f'[[FIGCAP_START]] {cap_inner.strip()} [[FIGCAP_END]]')
    parts.append('')
    return '\n\n'.join(parts)


def convert_table_block(block):
    cap_inner = extract_cmd_content(block, '\\caption*{')
    cap_inner = unwrap_textcolor(cap_inner).strip()

    tab_m = re.search(r'\\begin\{tabular\}.*?\\end\{tabular\}', block, flags=re.S)
    tab_tex = tab_m.group(0) if tab_m else ''
    # Clean tabular rules & header styling so Pandoc parses every row cleanly
    tab_tex = re.sub(r'\\toprule\[[^\]]*\]', r'\\toprule', tab_tex)
    tab_tex = re.sub(r'\\midrule\[[^\]]*\]', r'\\midrule', tab_tex)
    tab_tex = re.sub(r'\\bottomrule\[[^\]]*\]', r'\\bottomrule', tab_tex)
    tab_tex = unwrap_textcolor(tab_tex)
    tab_tex = unwrap_command(tab_tex, 'textsf')

    notes_m = re.search(r'\\begin\{flushleft\}(.*?)\\end\{flushleft\}', block, flags=re.S)
    notes_inner = ''
    if notes_m:
        nt = notes_m.group(1)
        nt = re.sub(r'\\fontsize\{[^}]*\}\{[^}]*\}\\selectfont', '', nt)
        nt = re.sub(r'\\color\{[^}]*\}', '', nt)
        nt = nt.strip()
        if nt.startswith('{') and nt.endswith('}'):
            nt = nt[1:-1].strip()
        notes_inner = nt

    parts = ['']
    if cap_inner:
        parts.append(f'[[TABCAP_START]] {cap_inner} [[TABCAP_END]]')
    if tab_tex:
        parts.append(tab_tex)
    if notes_inner:
        parts.append(f'[[TABNOTES_START]] {notes_inner} [[TABNOTES_END]]')
    parts.append('')
    return '\n\n'.join(parts)


def prepare_manuscript_latex_for_pandoc():
    raw = open(os.path.join(V7_DIR, 'MANUSCRIPT_JMM_V7.tex'), encoding='utf-8').read()

    # Extract header pieces (all inside \twocolumn[{ ... }])
    title_str = 'Scalable Contact-Gated Stochastic Operators for Macromolecular Backbone Dynamics in Explicit Solvent'
    ctx_m = re.search(r'\\textbf\{Context\}\s*(.*?)\\par\}', raw, flags=re.S)
    mth_m = re.search(r'\\textbf\{Methods\}\s*(.*?)\\par\}', raw, flags=re.S)
    kw_m = re.search(r'Keywords:\s*(.*?)\}\\par\}', raw, flags=re.S)

    ctx_tex = ctx_m.group(1).strip() if ctx_m else ''
    mth_tex = mth_m.group(1).strip() if mth_m else ''
    kw_tex = kw_m.group(1).strip() if kw_m else ''

    # Body from Introduction to \end{document}
    body = raw.split(r'\section*{\MakeUppercase{Introduction}}', 1)[1].split(r'\end{document}')[0]
    body = r'\section*{\MakeUppercase{Introduction}}' + '\n' + body

    # Replace figure* and table* blocks cleanly
    body = re.sub(r'\\begin\{figure\*\}.*?\\end\{figure\*\}',
                  lambda m: convert_figure_block(m.group(0)), body, flags=re.S)
    body = re.sub(r'\\begin\{table\*\}.*?\\end\{table\*\}',
                  lambda m: convert_table_block(m.group(0)), body, flags=re.S)

    # Unwrap font-size grouping around References enumerate so ALL 72 items parse cleanly
    body = re.sub(
        r'\{\\fontsize\{[^}]*\}\{[^}]*\}\\selectfont\\normalfont\\upshape\\color\{[^}]*\}\s*(\\begin\{enumerate\}.*?\\end\{enumerate\})\s*\}',
        r'\1',
        body,
        flags=re.S,
    )

    # Strip enumitem options from enumerate/itemize
    body = re.sub(r'\\begin\{(enumerate|itemize)\}\[[^\]]*\]', r'\\begin{\1}', body)

    # Clean section & subsection titles
    body = re.sub(
        r'\\section\*\{\\MakeUppercase\{([^}]+)\}\}',
        lambda m: f'\\section*{{{TITLE_CASE_MAP.get(m.group(1), m.group(1))}}}',
        body,
    )

    # Remove label= from any remaining \item lines or \normalfont\upshape wrappers
    # Clean helper macros globally for Pandoc 3.14 OMML compatibility
    def clean_macros(txt):
        txt = txt.replace(r'\bm{', r'\boldsymbol{')
        txt = txt.replace(r'\Tr', r'\operatorname{Tr}')
        txt = txt.replace(r'\diag', r'\operatorname{diag}')
        txt = txt.replace(r'\mbox{Dynamics}', 'Dynamics')
        txt = re.sub(r'\\vspace\{[^}]*\}', '', txt)
        txt = re.sub(r'\\captionsetup\{[^}]*\}', '', txt)
        txt = re.sub(r'\\renewcommand\{\\arraystretch\}\{[^}]*\}', '', txt)
        txt = re.sub(r'\\setlength\{\\tabcolsep\}\{[^}]*\}', '', txt)
        txt = txt.replace(r'\normalfont\upshape', '')
        txt = unwrap_textcolor(txt)
        return txt

    header_tex = f"""
[[KICKER]] ORIGINAL PAPER | JOURNAL OF MOLECULAR MODELING

[[TITLE]] {title_str}

[[AUTHORS]] Mehardeep Singh\\textsuperscript{{a,*}} and Gurarpit Singh\\textsuperscript{{b}}

[[AFFIL]] \\textsuperscript{{a}}Sri Chaitanya Educational Institutions, Chandigarh, India \\quad \\textsuperscript{{b}}Vivekananda Institute of Professional Studies (VIPS), Guru Gobind Singh Indraprastha University (GGSIPU), Delhi, India

[[CORRESP]] \\textsuperscript{{*}}Correspondence: Mehardeep Singh (email: \\href{{mailto:mehardeep.sim@gmail.com}}{{mehardeep.sim@gmail.com}}). Co-author email: Gurarpit Singh (\\href{{mailto:gurarpit.sml@gmail.com}}{{gurarpit.sml@gmail.com}}).

[[ABS_CTX]] \\textbf{{Context}} {ctx_tex}

[[ABS_MTH]] \\textbf{{Methods}} {mth_tex}

[[ABS_KW]] \\textbf{{Keywords:}} {kw_tex}
"""

    full_tex = (
        '\\documentclass{article}\n'
        '\\usepackage{amsmath,amssymb,amsfonts,mathtools,graphicx,booktabs,hyperref}\n'
        '\\begin{document}\n'
        + clean_macros(header_tex) + '\n\n'
        + clean_macros(body) + '\n'
        '\\end{document}\n'
    )
    return full_tex


# ---------------------------------------------------------------------------
# Post-Processing Polish on Generated DOCX (Preserves ALL Native OMML Math!)
# ---------------------------------------------------------------------------
def strip_marker_prefix_keep_xml(para, marker):
    """Remove marker text from paragraph runs without disturbing math or formatting."""
    for run in para.runs:
        if marker in run.text:
            run.text = run.text.replace(marker, '', 1)
            return True
    return False


def strip_all_markers_keep_xml(para, markers):
    """Remove marker tokens across runs safely."""
    for mk in markers:
        for run in para.runs:
            while mk in run.text:
                run.text = run.text.replace(mk, '')
    # Trim leading/trailing whitespace on first/last text run
    if para.runs:
        para.runs[0].text = para.runs[0].text.lstrip()
        para.runs[-1].text = para.runs[-1].text.rstrip()


def style_runs(para, size_pt=None, color=None, bold=None, italic=None, font_name='Calibri'):
    for run in para.runs:
        if font_name:
            run.font.name = font_name
        if size_pt is not None:
            run.font.size = Pt(size_pt)
        if color is not None:
            run.font.color.rgb = color
        if bold is not None:
            run.font.bold = bold
        if italic is not None:
            run.font.italic = italic


def set_image_width_in(para, width_in=6.55):
    """Resize inline drawing inside paragraph proportionally to target width."""
    a_ns = 'http://schemas.openxmlformats.org/drawingml/2006/main'
    wp_ns = 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'
    target_cx = int(round(width_in * 914400))
    for ext in para._p.findall(f'.//{{{wp_ns}}}extent'):
        cx = int(ext.get('cx', '0'))
        cy = int(ext.get('cy', '0'))
        if cx > 0 and cy > 0:
            new_cy = int(round(cy * (target_cx / cx)))
            ext.set('cx', str(target_cx))
            ext.set('cy', str(new_cy))
            # Also update inner a:xfrm/a:ext
            for a_ext in para._p.findall(f'.//{{{a_ns}}}xfrm/{{{a_ns}}}ext'):
                if int(a_ext.get('cx', '0')) == cx:
                    a_ext.set('cx', str(target_cx))
                    a_ext.set('cy', str(new_cy))


def style_table_academic(table, col_fracs, header_pt, body_pt, left_cols=(0, 1)):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders_none(table)
    set_table_width_inches(table, 7.06, col_fracs)

    n_rows = len(table.rows)
    for ri, row in enumerate(table.rows):
        set_row_flag(row, 'w:cantSplit')
        if ri == 0:
            set_row_flag(row, 'w:tblHeader')
        for ci, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=42 if ri == 0 else 30, bottom=42 if ri == 0 else 30,
                             left=40 if len(col_fracs) > 9 else 55,
                             right=40 if len(col_fracs) > 9 else 55)
            if ri == 0:
                set_cell_shading(cell, NAVY_HEX)
                set_cell_borders(cell, top=(12, NAVY_HEX), bottom=(8, NAVY_HEX))
            elif ri == n_rows - 1:
                if ri % 2 == 0:
                    set_cell_shading(cell, ALT_ROW_HEX)
                set_cell_borders(cell, top=(4, BORDER_HEX), bottom=(12, NAVY_HEX))
            else:
                if ri % 2 == 0:
                    set_cell_shading(cell, ALT_ROW_HEX)
                set_cell_borders(cell, bottom=(4, BORDER_HEX))

            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.05
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (ci in left_cols or (ri > 0 and ci == len(col_fracs) - 1 and len(col_fracs) == 7)) else WD_ALIGN_PARAGRAPH.CENTER
                if ri == 0:
                    style_runs(p, size_pt=header_pt, color=WHITE, bold=True)
                else:
                    style_runs(p, size_pt=body_pt, color=CHARCOAL)
                # Ensure OMML inside table cells scales cleanly
                m_ns = 'http://schemas.openxmlformats.org/officeDocument/2006/math'
                w_ns = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
                sz_half = str(int(round((header_pt if ri == 0 else body_pt) * 2)))
                col_hex = 'FFFFFF' if ri == 0 else CHARCOAL_HEX
                for mr in p._p.findall(f'.//{{{m_ns}}}r'):
                    rPr = mr.find(f'{{{w_ns}}}rPr')
                    if rPr is None:
                        rPr = OxmlElement('w:rPr')
                        mr.insert(0, rPr)
                    for old in rPr.findall(f'{{{w_ns}}}sz'):
                        rPr.remove(old)
                    rPr.append(parse_xml(f'<w:sz {nsdecls("w")} w:val="{sz_half}"/>'))
                    for old in rPr.findall(f'{{{w_ns}}}szCs'):
                        rPr.remove(old)
                    rPr.append(parse_xml(f'<w:szCs {nsdecls("w")} w:val="{sz_half}"/>'))
                    for old in rPr.findall(f'{{{w_ns}}}color'):
                        rPr.remove(old)
                    rPr.append(parse_xml(f'<w:color {nsdecls("w")} w:val="{col_hex}"/>'))


def _make_w_run(text, bold=False, italic=False, vert=None, rpr_proto=None):
    w_ns = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
    r = OxmlElement('w:r')
    rPr = deepcopy(rpr_proto) if rpr_proto is not None else OxmlElement('w:rPr')
    # Remove any conflicting bold/italic/vertAlign
    for tag in ('b', 'bCs', 'i', 'iCs', 'vertAlign'):
        for old in rPr.findall(f'{{{w_ns}}}{tag}'):
            rPr.remove(old)
    if bold:
        rPr.append(OxmlElement('w:b'))
    if italic:
        rPr.append(OxmlElement('w:i'))
    if vert in ('superscript', 'subscript'):
        va = OxmlElement('w:vertAlign')
        va.set(qn('w:val'), vert)
        rPr.append(va)
    r.append(rPr)
    t = OxmlElement('w:t')
    t.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
    t.text = text
    r.append(t)
    return r


def _combining_for_accent(ch):
    return {
        '^': '\u0302', '\u02c6': '\u0302', '\u0302': '\u0302',
        '\u00af': '\u0304', '\u0304': '\u0304', '_': '\u0304', '\u203e': '\u0304',
        '\u02d9': '\u0307', '.': '\u0307', '\u0307': '\u0307',
        '~': '\u0303', '\u0303': '\u0303',
    }.get(ch, '')


def _flatten_omath_node(node, rpr_proto, vert=None):
    """Return list of <w:r> elements for a simple OMML node, or None if 2D layout."""
    m_ns = 'http://schemas.openxmlformats.org/officeDocument/2006/math'
    w_ns = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
    tag = node.tag.split('}')[-1]

    if tag in ('f', 'rad', 'nary', 'm', 'eqArr', 'bar', 'box', 'borderBox', 'groupChr', 'limLow', 'limUpp'):
        # Keep true 2D math structures as native OMML
        return None

    if tag in ('oMath', 'e', 'sup', 'sub'):
        runs = []
        for child in node:
            sub = _flatten_omath_node(child, rpr_proto, vert=vert)
            if sub is None:
                return None
            runs.extend(sub)
        return runs

    if tag == 'r':
        t_el = node.find(f'{{{m_ns}}}t')
        if t_el is None or t_el.text is None:
            return []
        txt = t_el.text
        mrPr = node.find(f'{{{m_ns}}}rPr')
        sty_el = mrPr.find(f'{{{m_ns}}}sty') if mrPr is not None else None
        sty = sty_el.get(qn('m:val')) if sty_el is not None else None
        nor_el = mrPr.find(f'{{{m_ns}}}nor') if mrPr is not None else None
        scr_el = mrPr.find(f'{{{m_ns}}}scr') if mrPr is not None else None
        # Bold if proto is bold or OMML requests bold/bi
        proto_b = rpr_proto is not None and rpr_proto.find(f'{{{w_ns}}}b') is not None
        is_bold = proto_b or (sty in ('b', 'bi'))
        # Italicize single/variable math letters (upright for p/nor/digits/operators/double-struck)
        if nor_el is not None or sty in ('p', 'b'):
            is_italic = False
        elif scr_el is not None and scr_el.get(qn('m:val')) in ('double-struck', 'script'):
            is_italic = False
        else:
            has_alpha = any(ch.isalpha() for ch in txt)
            is_italic = has_alpha
        return [_make_w_run(txt, bold=is_bold, italic=is_italic, vert=vert, rpr_proto=rpr_proto)]

    if tag == 'sSup':
        e_el = node.find(f'{{{m_ns}}}e')
        sup_el = node.find(f'{{{m_ns}}}sup')
        r_e = _flatten_omath_node(e_el, rpr_proto, vert=vert) if e_el is not None else []
        r_s = _flatten_omath_node(sup_el, rpr_proto, vert='superscript') if sup_el is not None else []
        if r_e is None or r_s is None:
            return None
        return r_e + r_s

    if tag == 'sSub':
        e_el = node.find(f'{{{m_ns}}}e')
        sub_el = node.find(f'{{{m_ns}}}sub')
        r_e = _flatten_omath_node(e_el, rpr_proto, vert=vert) if e_el is not None else []
        r_s = _flatten_omath_node(sub_el, rpr_proto, vert='subscript') if sub_el is not None else []
        if r_e is None or r_s is None:
            return None
        return r_e + r_s

    if tag == 'sSubSup':
        e_el = node.find(f'{{{m_ns}}}e')
        sub_el = node.find(f'{{{m_ns}}}sub')
        sup_el = node.find(f'{{{m_ns}}}sup')
        r_e = _flatten_omath_node(e_el, rpr_proto, vert=vert) if e_el is not None else []
        r_sub = _flatten_omath_node(sub_el, rpr_proto, vert='subscript') if sub_el is not None else []
        r_sup = _flatten_omath_node(sup_el, rpr_proto, vert='superscript') if sup_el is not None else []
        if r_e is None or r_sub is None or r_sup is None:
            return None
        return r_e + r_sub + r_sup

    if tag == 'acc':
        accPr = node.find(f'{{{m_ns}}}accPr')
        chr_el = accPr.find(f'{{{m_ns}}}chr') if accPr is not None else None
        acc_ch = chr_el.get(qn('m:val')) if chr_el is not None else '\u0302'
        comb = _combining_for_accent(acc_ch)
        e_el = node.find(f'{{{m_ns}}}e')
        r_e = _flatten_omath_node(e_el, rpr_proto, vert=vert) if e_el is not None else []
        if r_e is None:
            return None
        if r_e and comb:
            t_el = r_e[0].find(f'{{{w_ns}}}t')
            if t_el is not None and t_el.text:
                t_el.text = t_el.text + comb
        return r_e

    if tag == 'd':
        # Simple inline parentheses/brackets only if inner is simple
        dPr = node.find(f'{{{m_ns}}}dPr')
        beg = dPr.find(f'{{{m_ns}}}begChr').get(qn('m:val')) if (dPr is not None and dPr.find(f'{{{m_ns}}}begChr') is not None) else '('
        end = dPr.find(f'{{{m_ns}}}endChr').get(qn('m:val')) if (dPr is not None and dPr.find(f'{{{m_ns}}}endChr') is not None) else ')'
        sep = dPr.find(f'{{{m_ns}}}sepChr').get(qn('m:val')) if (dPr is not None and dPr.find(f'{{{m_ns}}}sepChr') is not None) else ','
        es = node.findall(f'{{{m_ns}}}e')
        out = [_make_w_run(beg, rpr_proto=rpr_proto, vert=vert)]
        for idx, e_el in enumerate(es):
            if idx > 0:
                out.append(_make_w_run(sep, rpr_proto=rpr_proto, vert=vert))
            r_e = _flatten_omath_node(e_el, rpr_proto, vert=vert)
            if r_e is None:
                return None
            out.extend(r_e)
        out.append(_make_w_run(end, rpr_proto=rpr_proto, vert=vert))
        return out

    return []


def convert_simple_omath_to_runs(doc):
    """Replace inline <m:oMath> (outside <m:oMathPara>) lacking fractions/roots/sums
    with native Word <w:r> runs (Unicode + italic + sub/superscript) so every number,
    unit, Greek letter, and table entry renders universally across Word, Pages,
    Google Docs, LibreOffice, QuickLook, and SNAPP's DOCX converter."""
    m_ns = 'http://schemas.openxmlformats.org/officeDocument/2006/math'
    w_ns = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
    body = doc.element.body
    converted = 0
    kept = 0
    for om in list(body.findall(f'.//{{{m_ns}}}oMath')):
        parent = om.getparent()
        if parent is None or parent.tag == f'{{{m_ns}}}oMathPara':
            kept += 1
            continue
        # Borrow font/size/color from sibling <w:r> in same paragraph (fallback Calibri 9.3pt)
        rpr_proto = None
        for sib in parent:
            if sib.tag == f'{{{w_ns}}}r':
                srpr = sib.find(f'{{{w_ns}}}rPr')
                if srpr is not None:
                    rpr_proto = srpr
                    break
        runs = _flatten_omath_node(om, rpr_proto)
        if runs is None:
            kept += 1
            continue
        # Replace <m:oMath> with the flattened <w:r> sequence
        idx = list(parent).index(om)
        parent.remove(om)
        for offset, r in enumerate(runs):
            parent.insert(idx + offset, r)
        converted += 1
    print(f'  Inline math polish: converted {converted} simple OMML nodes -> native Word runs; kept {kept} complex OMML equations.')


def polish_manuscript_docx(docx_path):
    doc = Document(docx_path)
    set_doc_margins_and_headers(doc, lr_in=0.72, tb_in=0.70)

    # First pass: handle markers & paragraph styling while preserving OMML XML
    in_refs = False
    paras_to_drop = []

    for i, p in enumerate(doc.paragraphs):
        raw_t = p.text.strip()

        # Check empty marker-only lines produced around images
        if raw_t in ('[[IMG_START]]', '[[IMG_END]]'):
            paras_to_drop.append(p)
            continue

        if raw_t.startswith('[[KICKER]]'):
            strip_all_markers_keep_xml(p, ['[[KICKER]]'])
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(3)
            style_runs(p, size_pt=8.2, color=CRIMSON, bold=True)
            set_para_shading_and_borders(p, top=(18, NAVY_HEX, 5))
            continue

        if raw_t.startswith('[[TITLE]]'):
            strip_all_markers_keep_xml(p, ['[[TITLE]]'])
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.line_spacing = 1.08
            style_runs(p, size_pt=15.0, color=NAVY, bold=True)
            continue

        if raw_t.startswith('[[AUTHORS]]'):
            strip_all_markers_keep_xml(p, ['[[AUTHORS]]'])
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2)
            style_runs(p, size_pt=9.8, color=CHARCOAL, bold=True)
            continue

        if raw_t.startswith('[[AFFIL]]'):
            strip_all_markers_keep_xml(p, ['[[AFFIL]]'])
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(1.5)
            style_runs(p, size_pt=8.2, color=DARKGRAY)
            continue

        if raw_t.startswith('[[CORRESP]]'):
            strip_all_markers_keep_xml(p, ['[[CORRESP]]'])
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(8)
            style_runs(p, size_pt=8.0, color=DARKGRAY)
            continue

        if raw_t.startswith('[[ABS_CTX]]'):
            strip_all_markers_keep_xml(p, ['[[ABS_CTX]]'])
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.08)
            p.paragraph_format.right_indent = Inches(0.08)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.12
            style_runs(p, size_pt=8.8, color=CHARCOAL)
            set_para_shading_and_borders(p, fill_hex=ALT_ROW_HEX, top=(12, NAVY_HEX, 5))
            continue

        if raw_t.startswith('[[ABS_MTH]]'):
            strip_all_markers_keep_xml(p, ['[[ABS_MTH]]'])
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.08)
            p.paragraph_format.right_indent = Inches(0.08)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.12
            style_runs(p, size_pt=8.8, color=CHARCOAL)
            set_para_shading_and_borders(p, fill_hex=ALT_ROW_HEX)
            continue

        if raw_t.startswith('[[ABS_KW]]'):
            strip_all_markers_keep_xml(p, ['[[ABS_KW]]'])
            p.paragraph_format.left_indent = Inches(0.08)
            p.paragraph_format.right_indent = Inches(0.08)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(10)
            p.paragraph_format.line_spacing = 1.10
            style_runs(p, size_pt=8.2, color=DARKGRAY)
            set_para_shading_and_borders(p, fill_hex=ALT_ROW_HEX, bottom=(12, NAVY_HEX, 5))
            continue

        if '[[IMG_START]]' in raw_t or '[[IMG_END]]' in raw_t or p._p.findall('.//{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}inline'):
            strip_all_markers_keep_xml(p, ['[[IMG_START]]', '[[IMG_END]]'])
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            set_image_width_in(p, width_in=6.60)
            continue

        if '[[FIGCAP_START]]' in raw_t or '[[FIGCAP_END]]' in raw_t:
            strip_all_markers_keep_xml(p, ['[[FIGCAP_START]]', '[[FIGCAP_END]]'])
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(8)
            p.paragraph_format.line_spacing = 1.09
            style_runs(p, size_pt=8.3, color=DARKGRAY)
            continue

        if '[[TABCAP_START]]' in raw_t or '[[TABCAP_END]]' in raw_t:
            strip_all_markers_keep_xml(p, ['[[TABCAP_START]]', '[[TABCAP_END]]'])
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.08
            p.paragraph_format.keep_with_next = True
            style_runs(p, size_pt=8.5, color=NAVY, bold=True)
            continue

        if '[[TABNOTES_START]]' in raw_t or '[[TABNOTES_END]]' in raw_t:
            strip_all_markers_keep_xml(p, ['[[TABNOTES_START]]', '[[TABNOTES_END]]'])
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(8)
            p.paragraph_format.line_spacing = 1.06
            style_runs(p, size_pt=7.7, color=DARKGRAY)
            continue

        # Track section headings
        if p.style.name == 'Heading 1':
            in_refs = (raw_t.strip() == 'References')
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            style_runs(p, size_pt=11.0, color=NAVY, bold=True)
            set_para_shading_and_borders(p, bottom=(6, NAVY_HEX, 2))
            continue

        if p.style.name == 'Heading 2':
            p.paragraph_format.space_before = Pt(7)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            style_runs(p, size_pt=9.8, color=CHARCOAL, bold=True, italic=True)
            continue

        if in_refs:
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(1.8)
            p.paragraph_format.line_spacing = 1.06
            style_runs(p, size_pt=7.9, color=CHARCOAL)
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.line_spacing = 1.13
            p.paragraph_format.space_after = Pt(4)
            style_runs(p, size_pt=9.3, color=CHARCOAL)

    # Remove empty marker paragraphs
    for p in paras_to_drop:
        parent = p._p.getparent()
        if parent is not None:
            parent.remove(p._p)

    # Polish inline OMML -> crisp native Word runs where no complex 2D layout exists
    # (keeps m:oMathPara displayed Eq. 1, fractions, square roots, sums, and matrices as native OMML!)
    convert_simple_omath_to_runs(doc)

    # Style Tables (Table 1: 12 cols, Table 2: 7 cols)
    for tbl in doc.tables:
        ncols = len(tbl.columns)
        if ncols == 12:
            # Table 1: 12 columns across 7.06 in (widened Enrich. col so 0.65 nm never wraps)
            fracs = [0.132, 0.098, 0.038, 0.056, 0.092, 0.050, 0.058, 0.060, 0.098, 0.092, 0.112, 0.114]
            style_table_academic(tbl, fracs, header_pt=6.2, body_pt=6.2, left_cols=(0, 1))
        elif ncols == 7:
            # Table 2: 7 columns across 7.06 in
            fracs = [0.145, 0.245, 0.095, 0.115, 0.085, 0.105, 0.210]
            style_table_academic(tbl, fracs, header_pt=7.2, body_pt=7.0, left_cols=(0, 1, 6))

    # Strip unused Pandoc default comments/titles & set clean core metadata
    doc.core_properties.title = 'Scalable Contact-Gated Stochastic Operators for Macromolecular Backbone Dynamics in Explicit Solvent'
    doc.core_properties.author = 'Mehardeep Singh and Gurarpit Singh'
    doc.core_properties.subject = 'Journal of Molecular Modeling (Submission e7854994-cf82-45b3-8e51-e9bd5fa6b0fb, Revision v.2.0)'

    doc.save(docx_path)


def build_manuscript_docx():
    tex_src = prepare_manuscript_latex_for_pandoc()
    out_docx = os.path.join(V7_DIR, 'MANUSCRIPT_JMM_V7.docx')

    with tempfile.TemporaryDirectory(prefix='jmm_docx_') as tmp:
        ref_docx = os.path.join(tmp, 'ref.docx')
        tmp_tex = os.path.join(tmp, 'ms.tex')
        create_reference_docx(ref_docx)
        with open(tmp_tex, 'w', encoding='utf-8') as f:
            f.write(tex_src)

        cmd = [
            PANDOC, tmp_tex,
            '-f', 'latex',
            '-t', 'docx',
            f'--reference-doc={ref_docx}',
            '-o', out_docx,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f'Pandoc failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}')

    polish_manuscript_docx(out_docx)
    print(f'Saved publication-grade DOCX -> {out_docx}')


def build_response_md_and_docx():
    tex_path = os.path.join(V7_DIR, 'RESPONSE_TO_REVIEWERS_JMM_V7.tex')
    md_path = os.path.join(V7_DIR, 'RESPONSE_TO_REVIEWERS_JMM_V7.md')
    docx_path = os.path.join(V7_DIR, 'RESPONSE_TO_REVIEWERS_JMM_V7.docx')

    with tempfile.TemporaryDirectory(prefix='jmm_resp_') as tmp:
        ref_docx = os.path.join(tmp, 'ref.docx')
        create_reference_docx(ref_docx)
        subprocess.run([PANDOC, tex_path, '-o', md_path], check=True)
        subprocess.run([PANDOC, tex_path, f'--reference-doc={ref_docx}', '-o', docx_path], check=True)

    # Polish response DOCX table & headings cleanly
    doc = Document(docx_path)
    set_doc_margins_and_headers(doc, header_left='Response to Reviewers',
                                header_right='Submission e7854994-cf82-45b3-8e51-e9bd5fa6b0fb',
                                lr_in=0.72, tb_in=0.70)
    for tbl in doc.tables:
        if len(tbl.columns) == 3:
            style_table_academic(tbl, [0.23, 0.39, 0.38], header_pt=7.8, body_pt=7.6, left_cols=(0, 1, 2))
    doc.core_properties.title = 'Point-by-Point Response to Reviewers — Journal of Molecular Modeling'
    doc.core_properties.author = 'Mehardeep Singh and Gurarpit Singh'
    doc.save(docx_path)
    print(f'Saved polished response MD & DOCX -> {md_path}, {docx_path}')


if __name__ == '__main__':
    build_manuscript_docx()
    build_response_md_and_docx()

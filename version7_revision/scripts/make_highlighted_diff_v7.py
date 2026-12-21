#!/usr/bin/env python3
"""
version7_revision/scripts/make_highlighted_diff_v7.py
=====================================================
Produces MANUSCRIPT_JMM_V7_HIGHLIGHTED.tex comparing MANUSCRIPT_JMM_V7.tex
against MANUSCRIPT_JMM_V4.tex (original submission v.1.0), highlighting new
or revised prose safely in blue for SNAPP's related-file marked-up slot.
"""
import os
import re
import difflib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
V4_TEX = os.path.join(ROOT, 'manuscripts', 'JMM_REVISION', 'MANUSCRIPT_JMM_V4.tex')
V7_TEX = os.path.join(ROOT, 'manuscripts', 'JMM_REVISION_V7', 'MANUSCRIPT_JMM_V7.tex')
OUT_TEX = os.path.join(ROOT, 'manuscripts', 'JMM_REVISION_V7', 'MANUSCRIPT_JMM_V7_HIGHLIGHTED.tex')


def norm(s):
    return re.sub(r'\s+', ' ', s.strip())


def main():
    v4 = open(V4_TEX, encoding='utf-8').read()
    v7 = open(V7_TEX, encoding='utf-8').read()

    v4_body = v4.split(r'\begin{document}')[1]
    v4_paras = {norm(p) for p in re.split(r'\n\s*\n', v4_body) if len(norm(p)) > 30}

    def is_similar_to_v4(p):
        np_ = norm(p)
        if np_ in v4_paras:
            return True
        for vp in v4_paras:
            if abs(len(np_) - len(vp)) < 0.25 * max(len(np_), len(vp), 1):
                if difflib.SequenceMatcher(None, np_[:300], vp[:300]).ratio() > 0.90:
                    if difflib.SequenceMatcher(None, np_, vp).ratio() > 0.92:
                        return True
        return False

    out = v7.replace(
        r'\definecolor{navyblue}{HTML}{002F6C}',
        r'\definecolor{navyblue}{HTML}{002F6C}' + '\n' + r'\definecolor{revblue}{HTML}{1D4ED8}'
    )
    out = out.replace(
        r'\textcolor{crimson}{ORIGINAL PAPER}',
        r'\textcolor{revblue}{MARKED-UP REVISION (BLUE = NEW OR REVISED VS.\ V1.0)}'
    )

    parts = out.split(r'\section*{\MakeUppercase{Introduction}}', 1)
    head, rest = parts[0], parts[1]
    rest_parts = rest.split(r'\section*{\MakeUppercase{References}}', 1)
    body, tail = rest_parts[0], rest_parts[1]

    for marker in (r'\textbf{Context}', r'\textbf{Methods}'):
        pat = re.compile(r'(' + re.escape(marker) + r'.*?)(\\par\})', flags=re.S)
        head = pat.sub(lambda m: r'\textcolor{revblue}{' + m.group(1) + '}' + m.group(2), head, count=1)

    skip_prefixes = (
        r'\begin{table', r'\begin{figure', r'\section', r'\subsection', r'\end{', r'\[', r'\begin{enumerate}', r'\item'
    )
    new_blocks = []
    for blk in re.split(r'(\n\s*\n)', body):
        s = blk.strip()
        if (
            not s
            or s.startswith(skip_prefixes)
            or r'\begin{table' in s
            or r'\begin{figure' in s
            or r'\end{table' in s
            or r'\end{figure' in s
            or r'\section*' in s
            or r'\subsection*' in s
            or r'\begin{enumerate}' in s
            or (s.startswith('\\') and not s.startswith((r'\textbf{', r'\textit{')))
        ):
            new_blocks.append(blk)
            continue
        if is_similar_to_v4(s):
            new_blocks.append(blk)
        else:
            new_blocks.append(r'{\color{revblue}' + blk + '}')
    body_hl = ''.join(new_blocks)

    body_hl = body_hl.replace(r'\caption*{\textbf{Fig.', r'\caption*{\textcolor{revblue}{[REVISED]} \textbf{Fig.')
    body_hl = body_hl.replace(r'\caption*{\textcolor{navyblue}{Table ', r'\caption*{\textcolor{revblue}{[REVISED]} \textcolor{navyblue}{Table ')

    final = head + r'\section*{\MakeUppercase{Introduction}}' + body_hl + r'\section*{\MakeUppercase{References}}' + tail
    with open(OUT_TEX, 'w', encoding='utf-8') as f:
        f.write(final)
    print(f"Wrote highlighted diff LaTeX -> {OUT_TEX}")


if __name__ == '__main__':
    main()

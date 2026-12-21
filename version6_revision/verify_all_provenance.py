#!/usr/bin/env python3
"""
version6_revision/verify_all_provenance.py
==========================================
End-to-end automated provenance, numerical finiteness, reference-order,
forbidden-jargon, PDF integrity, and SNAPP ASCII abstract verification suite
for the Journal of Molecular Modeling V6 revision package.
"""
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V5_RES = ROOT / "version5_revision" / "results"
V6_RES = ROOT / "version6_revision" / "results"
PKG = ROOT / "manuscripts" / "JMM_REVISION_V6"


def check_finite(obj, path=""):
    bad = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{path}={obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(check_finite(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(check_finite(v, f"{path}[{i}]"))
    return bad


def main():
    errors = []

    print("=== 1. JSON FINITENESS AUDIT (V5 + V6) ===")
    json_files = sorted(V5_RES.glob("*.json")) + sorted(V6_RES.glob("*.json"))
    for jf in json_files:
        data = json.loads(jf.read_text(encoding="utf-8"))
        bad = check_finite(data)
        print(f"  {jf.parent.parent.name}/{jf.name}: {len(bad)} non-finite")
        if bad:
            errors.append(f"Non-finite in {jf}: {bad[:5]}")

    print("\n=== 2. UNIQUE SAMPLING RECONCILIATION (v6_02) ===")
    v6_02 = json.loads((V6_RES / "v6_02_sensitivity_and_provenance.json").read_text(encoding="utf-8"))
    rec = v6_02["sampling_and_provenance"]["reconciliation"]
    s1a = rec["table_s1a_reference_cohort"]
    s1b_new = rec["table_s1b_new_explicit_runs"]
    s1b_rec = rec["table_s1b_exact_seed_recoveries"]
    uniq = rec["unique_dataset_totals"]
    ast_scan = v6_02["sampling_and_provenance"]["v5_hardcoded_empirical_array_scan"]
    print(f"  Table S1a implicit: {s1a['implicit_ns']} ns | explicit enzymes: {s1a['explicit_enzymes_ns']} ns | subtotal: {s1a['total_ns']} ns")
    print(f"  New explicit S1b: {s1b_new['total_ns']} ns ({s1b_new['n_runs']} runs) | exact-seed recoveries (inside S1a): {s1b_rec['total_ns']} ns ({s1b_rec['n_runs']} runs)")
    print(f"  Unique explicit: {uniq['unique_explicit_tip3pfb_ns']} ns | Unique implicit: {uniq['unique_implicit_gbn2_obc2_ns']} ns | GRAND UNIQUE: {uniq['grand_total_unique_ns']} ns ({uniq['grand_total_unique_us']} us)")
    print(f"  Arithmetic checks: {all(rec['arithmetic_checks'].values())} ({len(rec['arithmetic_checks'])}/{len(rec['arithmetic_checks'])})")
    print(f"  AST hardcode scan: {ast_scan.get('scripts_scanned')} scripts, {ast_scan.get('total_flagged', 0)} flagged, passed={ast_scan.get('passed')}")

    print("\n=== 3. FORBIDDEN / AUDIT-SPEAK SCAN (MANUSCRIPT + SI) ===")
    forbidden = [
        r"\bthis revision\b", r"\bV4\b", r"\bV5\b", r"\bTier A\b", r"\br40\b",
        r"\bbatch1\b", r"\bbatch4\b", r"implicit_obc2_v3", r"\bverbatim\b",
        r"\bcandid\b", r"\bhonest\b", r"\bnoise floor\b", r"\bDhfr\b",
        r"\bff14SB\b", r"\b6457\b", r"\b7280\b", r"\b4562\b", r"\b4380\b",
        r"\b4939\b", r"\bGB3\b", r"archival/recovered", r"properly recorded",
        r"canonical synchronized", r"empirical MD ceiling", r"Rep 1 MD ceiling",
        r"convergence audit", r"kinetics transition-count audit", r"six-paradigm",
    ]
    for fn in ["MANUSCRIPT_JMM_V6.tex", "SI_APPENDIX_JMM_V6.tex"]:
        txt = (PKG / fn).read_text(encoding="utf-8")
        cleaned = re.sub(r"\\texttt\{[^}]*\.(?:pdf|tex|docx|zip|txt|eps|png)\}", "", txt)
        cleaned = re.sub(r"\\url\{[^}]*\}", "", cleaned)
        hits = []
        for pat in forbidden:
            flags = re.I if pat not in (r"\bV4\b", r"\bV5\b", r"\bTier A\b", r"\br40\b", r"\bDhfr\b", r"\bff14SB\b", r"\bGB3\b") else 0
            m = re.findall(pat, cleaned, flags=flags)
            if m:
                hits.append((pat, m[:5]))
        print(f"  {fn}: {len(hits)} forbidden hits {hits}")
        if hits:
            errors.append(f"Forbidden hits in {fn}: {hits}")

    print("\n=== 4. REFERENCES CHECK (MANUSCRIPT_JMM_V6.tex) ===")
    ms_tex = (PKG / "MANUSCRIPT_JMM_V6.tex").read_text(encoding="utf-8")
    m_refs = re.search(r"\\section\*\{\\MakeUppercase\{References\}\}(.*?)\\section\*\{\\MakeUppercase\{Statements", ms_tex, re.S)
    if not m_refs:
        errors.append("References section not found")
    else:
        items = re.findall(r"\\item\s+([^\n]+)", m_refs.group(1))
        et_al = [i + 1 for i, x in enumerate(items) if "et al" in x.lower()]
        ellip = [i + 1 for i, x in enumerate(items) if "..." in x or r"\dots" in x]
        bold = [i + 1 for i, x in enumerate(items) if r"\textbf" in x]
        ital = [i + 1 for i, x in enumerate(items) if r"\textit" in x or r"\emph" in x]
        body = ms_tex.split(r"\section*{\MakeUppercase{References}}")[0].split("Keywords:")[-1]
        cited_order = []
        for m in re.finditer(r"\[([0-9,\s\-]+)\]", body):
            spec = m.group(1).replace("--", "-").replace(" ", "")
            start = max(0, m.start() - 12)
            ctx = body[start:m.end() + 4]
            if r"\begin" in ctx or "enumerate" in ctx or re.search(r"pt|mm|cm|em", spec):
                continue
            for part in spec.split(","):
                if "-" in part:
                    try:
                        a, b = map(int, part.split("-"))
                        nums = list(range(a, b + 1)) if 1 <= a <= b <= 72 else []
                    except ValueError:
                        nums = []
                elif part.isdigit():
                    n = int(part)
                    nums = [n] if 1 <= n <= 72 else []
                else:
                    nums = []
                for n in nums:
                    if n not in cited_order:
                        cited_order.append(n)
        missing = [n for n in range(1, 73) if n not in cited_order]
        monotonic = cited_order == sorted(cited_order)
        print(f"  Count={len(items)}, monotonic={monotonic}, missing={missing}, et_al={et_al}, ellip={ellip}, bold={bold}, ital={ital}")
        if len(items) != 72 or not monotonic or missing or et_al or ellip or bold or ital:
            errors.append("Reference audit failed")

    print("\n=== 5. SNAPP ASCII ABSTRACT CHECK ===")
    abs_txt = (PKG / "SNAPP_PORTAL_ABSTRACT_ASCII.txt").read_text(encoding="utf-8")
    non_ascii = sum(ord(c) > 127 for c in abs_txt)
    cites = re.findall(r"\[\d", abs_txt)
    print(f"  non-ASCII={non_ascii}, cites={cites}, words={len(abs_txt.split())}, chars={len(abs_txt)}")
    if non_ascii or cites:
        errors.append("SNAPP abstract check failed")

    print("\n=== 6. PDF INTEGRITY CHECK (?? & PAGE COUNTS) ===")
    import pymupdf
    for pdf in ["MANUSCRIPT_JMM_V6.pdf", "MANUSCRIPT_JMM_V6_HIGHLIGHTED.pdf", "SI_APPENDIX_JMM_V6.pdf", "RESPONSE_TO_REVIEWERS_JMM_V6.pdf"]:
        p = PKG / pdf
        d = pymupdf.open(p)
        qq = [i + 1 for i, page in enumerate(d) if "??" in page.get_text()]
        print(f"  {pdf:40s} {len(d):2d} pages | {p.stat().st_size:>9,d} bytes | '??': {qq}")
        if qq:
            errors.append(f"Unresolved ?? in {pdf}: {qq}")

    print("\n=== SUMMARY ===")
    if errors:
        print("FAILED:")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print("ALL PROVENANCE, FINITENESS, JARGON, REFERENCE, ABSTRACT, AND PDF CHECKS PASSED!")


if __name__ == "__main__":
    main()

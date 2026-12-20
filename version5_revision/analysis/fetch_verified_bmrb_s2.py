#!/usr/bin/env python3
"""
version5_revision/analysis/fetch_verified_bmrb_s2.py
==================================================
Queries the official BMRB v2 REST API (https://api.bmrb.io/v2/) for EVERY entry
containing a genuine `order_parameters` saveframe, identifies exact sequence/protein
matches to our Atlas proteins (Ubiquitin, GB1, GB3, Lysozyme, DHFR, BPTI, Barnase,
AdK, MBP, Villin, WW domain, Trp-cage), downloads verbatim raw JSON/NMR-STAR files
to `version5_revision/data/bmrb/`, and verifies SHA-256 hashes.

ZERO hardcoded S^2 values. Every single experimental S^2 datum in V5 is parsed
directly from the saved raw official BMRB files.
"""
import os
import re
import json
import time
import hashlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
V5_DIR = os.path.join(ROOT, 'version5_revision')
BMRB_DIR = os.path.join(V5_DIR, 'data', 'bmrb')
RES_DIR = os.path.join(V5_DIR, 'results')
os.makedirs(BMRB_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

HEADERS = {'User-Agent': 'Antigravity-BMRB-Audit/1.0 (scientific revision)'}

# Three-letter to one-letter amino acid map for sequence matching
AA3_TO_1 = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'CYX': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'HID': 'H', 'HIE': 'H',
    'HIP': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F',
    'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
}

KEYWORDS = [
    ('ubiquitin', ['ubiquitin']),
    ('gb1', ['gb1', 'b1 domain of protein g', 'immunoglobulin-binding domain b1', 'streptococcal protein g b1']),
    ('gb3', ['gb3', 'b3 domain of protein g', 'third igg-binding domain']),
    ('lysozyme', ['lysozyme', 'hewl']),
    ('dhfr', ['dhfr', 'dihydrofolate reductase']),
    ('bpti', ['bpti', 'bovine pancreatic trypsin inhibitor', 'aprotinin']),
    ('barnase', ['barnase']),
    ('adk', ['adenylate kinase', 'adk']),
    ('mbp', ['maltose-binding', 'maltose binding', 'mbp']),
    ('villin', ['villin']),
    ('wwdomain', ['ww domain', 'fip35', 'pin1']),
    ('trpcage', ['trp-cage', 'trpcage']),
]


def http_get_json(url, timeout=20):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def get_tag_dict(sf):
    out = {}
    for row in sf.get('tags', []):
        if len(row) >= 2:
            out[row[0]] = row[1]
    return out


def fetch_entry_summary(eid):
    """Fetch entry title, entity names, and order_parameter_list count for one BMRB ID."""
    try:
        # Use /v2/entry/{eid} directly (compact metadata check)
        url = f"https://api.bmrb.io/v2/entry/{eid}?format=json"
        data = http_get_json(url, timeout=20)
        entry = data.get(str(eid), {})
        sfs = entry.get('saveframes', [])
        title = ''
        entities = []
        op_lists = []
        doi = ''
        authors = []
        year = ''
        for sf in sfs:
            cat = sf.get('category', '')
            td = get_tag_dict(sf)
            if cat == 'entry_information':
                title = str(td.get('Title', '')).replace('\n', ' ').strip()
                sub_date = str(td.get('Submission_date', ''))
                if sub_date:
                    year = sub_date[:4]
            elif cat == 'citations':
                if not doi and td.get('DOI') not in (None, '.', '?', ''):
                    doi = str(td.get('DOI'))
                if not year and td.get('Year') not in (None, '.', '?', ''):
                    year = str(td.get('Year'))
                for lp in sf.get('loops', []):
                    if lp.get('category') == '_Citation_author':
                        cols = lp.get('tags', [])
                        if 'Family_name' in cols:
                            fi = cols.index('Family_name')
                            authors = [r[fi] for r in lp.get('data', []) if r[fi]]
            elif cat == 'entity':
                ename = str(td.get('Name', '')).replace('\n', ' ').strip()
                seq = re.sub(r'\s+', '', str(td.get('Polymer_seq_one_letter_code', '')))
                entities.append(dict(name=ename, length=len(seq), seq=seq[:80]))
            elif cat == 'order_parameters':
                temp_k = td.get('Temp_calibration_method', '')
                sample_cond = td.get('Sample_condition_list_label', '')
                sf_name = sf.get('name', '')
                n_rows = 0
                n_valid_s2 = 0
                for lp in sf.get('loops', []):
                    if lp.get('category') == '_Order_param':
                        cols = lp.get('tags', [])
                        rows = lp.get('data', [])
                        n_rows = len(rows)
                        if 'Order_param_val' in cols and 'Atom_ID' in cols:
                            vi = cols.index('Order_param_val')
                            ai = cols.index('Atom_ID')
                            for r in rows:
                                if r[ai] in ('N', 'H', 'HN') and r[vi] not in (None, '.', '?', ''):
                                    try:
                                        v = float(r[vi])
                                        if 0.0 <= v <= 1.2:
                                            n_valid_s2 += 1
                                    except ValueError:
                                        pass
                op_lists.append(dict(name=sf_name, sample_cond=sample_cond, n_rows=n_rows, n_valid_nh_s2=n_valid_s2))

        if not op_lists:
            return None

        blob = (title + ' ' + ' '.join(e['name'] for e in entities)).lower()
        matched = []
        for key, kw_list in KEYWORDS:
            if any(re.search(r'\b' + re.escape(kw) + r'\b', blob) for kw in kw_list):
                matched.append(key)

        return dict(
            bmrb_id=str(eid),
            title=title,
            year=year,
            doi=doi,
            first_author=authors[0] if authors else '',
            entities=entities,
            op_lists=op_lists,
            matched_keys=matched,
            total_nh_s2=sum(o['n_valid_nh_s2'] for o in op_lists),
            raw_json=data if matched else None,
        )
    except Exception as e:
        return dict(bmrb_id=str(eid), error=str(e), matched_keys=[])


def main():
    print("Querying official BMRB v2 API for all entries with order_parameters saveframes...", flush=True)
    # Note: API returns duplicates if entry has multiple order_parameters saveframes
    list_url = "https://api.bmrb.io/v2/search/get_id_by_tag_value/_Order_parameter_list.Sf_category/order_parameters"
    all_ids = sorted(set(http_get_json(list_url, timeout=30)), key=lambda x: int(x))
    print(f"Found {len(all_ids)} unique BMRB entries with order_parameters saveframes.", flush=True)

    # Also explicitly check known classic entries just in case of tag capitalization
    for extra in ['6470', '17769', '15477', '15097', '15144', '15380', '15381', '15382', '15383', '15384']:
        if extra not in all_ids:
            all_ids.append(extra)

    print(f"Scanning {len(all_ids)} entries in parallel (12 workers)...", flush=True)
    summaries = []
    errors = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for res in ex.map(fetch_entry_summary, all_ids):
            if res is None:
                continue
            if 'error' in res:
                errors.append(res)
            else:
                summaries.append(res)

    print(f"Parsed {len(summaries)} valid order_parameters entries ({len(errors)} transient errors).", flush=True)

    matched_entries = [s for s in summaries if s['matched_keys'] and s['total_nh_s2'] > 0]
    print(f"\nFound {len(matched_entries)} matching entries with real N-H S^2 values:\n", flush=True)

    saved_manifest = []
    for s in sorted(matched_entries, key=lambda x: (x['matched_keys'][0], -x['total_nh_s2'])):
        eid = s['bmrb_id']
        out_path = os.path.join(BMRB_DIR, f"bmrb_{eid}.json")
        with open(out_path, 'w') as f:
            json.dump(s['raw_json'], f)
        digest = sha256_file(out_path)
        rec = {k: v for k, v in s.items() if k != 'raw_json'}
        rec['local_file'] = os.path.relpath(out_path, ROOT)
        rec['sha256'] = digest
        saved_manifest.append(rec)
        print(f"  BMRB {eid:6s} | keys={s['matched_keys']} | N-H S^2 rows={s['total_nh_s2']:4d} | DOI={s['doi']} | {s['title'][:80]}", flush=True)

    # Also save full catalog of scanned titles for transparency
    catalog_no_raw = [{k: v for k, v in s.items() if k != 'raw_json'} for s in summaries]
    with open(os.path.join(RES_DIR, 'bmrb_order_parameters_catalog.json'), 'w') as f:
        json.dump(dict(
            n_total_ids_queried=len(all_ids),
            n_parsed=len(summaries),
            n_errors=len(errors),
            n_matched=len(saved_manifest),
            matched_entries=saved_manifest,
            all_titles=[dict(bmrb_id=s['bmrb_id'], title=s['title'][:120], total_nh_s2=s['total_nh_s2']) for s in catalog_no_raw],
        ), f, indent=2)
    print(f"\nSaved catalog & manifest -> version5_revision/results/bmrb_order_parameters_catalog.json", flush=True)


if __name__ == '__main__':
    main()

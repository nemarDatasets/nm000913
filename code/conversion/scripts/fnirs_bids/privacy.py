"""Privacy screen of a BIDS-NIRS tree. Never prints matched values: only file, location, kind and counts.

Scans text files (json/tsv/txt/md/README/CHANGES), every path component, and every string dataset/attribute of
.snirf (HDF5) files. Flags: calendar dates whose day is not 01, e-mail addresses, phone numbers, identifier keywords
(MRN, DOB, patient name ...), and optional forbidden tokens (e.g. source subject codes that were pseudonymised).
Usage: python -m fnirs_bids.privacy <tree> <report.json> [--tokens file]
"""
from __future__ import annotations

import json
import os
import re
import sys

MON = 'JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC'
DATES = [
    ('iso_date', re.compile(r'(?<!\d)(?:19|20)\d\d[-_/.](?:0[1-9]|1[0-2])[-_/.](\d\d)(?!\d)')),
    ('dmy_date', re.compile(r'(?<!\d)(\d{1,2})[./_-](?:0?[1-9]|1[0-2])[./_-](?:19|20)\d\d(?!\d)')),
    ('dmon_date', re.compile(r'\b(\d{1,2})[- ](?:' + MON + r')[A-Z]*[- ](?:19|20)?\d\d\b', re.I)),
    ('mond_date', re.compile(r'\b(?:' + MON + r')[a-z]* +(\d{1,2}),? +(?:19|20)\d\d\b', re.I)),
    ('compact_date', re.compile(r'(?<!\d)(?:19|20)\d\d(?:0[1-9]|1[0-2])(0[2-9]|[12]\d|3[01])(?!\d)')),
]
OTHER = {
    'email': re.compile(r'[\w.+-]+@[\w-]+\.[A-Za-z][\w.]*'),
    'keyword': re.compile(r'\b(MRN|medical record number|patient name|DOB|date of birth|birthdate|social security)\b', re.I),
    'phone': re.compile(r'(?<!\d)\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}(?!\d)'),
}
TEXT_EXT = ('.json', '.tsv', '.txt', '.md', '.csv', '.bidsignore')
# exact literals that are ours (campaign directory names, converter version strings); blanked before matching
DOI_RX = re.compile(r'\b10\.\d{4,9}/[^\s"\'<>]+')
ALLOW_LITERALS = ('fnirs-bids-20261104', 'fnirs500-20261103')
# e-mail domains of public tool authors embedded in files we did not write
ALLOW_EMAIL = re.compile(r'@(users\.noreply\.github\.com)$', re.I)


def scan_text(txt: str, tokens=()):
    for lit in ALLOW_LITERALS:
        txt = txt.replace(lit, ' ')
    out = []
    # DOIs carry posting dates (bioRxiv 10.1101/2024.05.12.123456); they are publication identifiers, not recording dates
    dtxt = DOI_RX.sub(' ', txt)
    for kind, rx in DATES:
        for m in rx.finditer(dtxt):
            if kind == 'compact_date' or int(m.group(1)) != 1:
                out.append(kind)
    for kind, rx in OTHER.items():
        for m in rx.finditer(txt):
            if kind == 'email' and ALLOW_EMAIL.search(m.group(0)):
                continue
            out.append(kind)
    low = txt.lower()
    for t in tokens:
        if t and re.search(r'(?<![a-z0-9])' + re.escape(t) + r'(?![a-z0-9])', low):
            out.append('forbidden_token')
    return out


def _h5_strings(path):
    import h5py
    import numpy as np
    vals = []
    with h5py.File(path, 'r') as f:
        def visit(name, ob):
            for a, v in ob.attrs.items():
                vals.append((name + '@' + a, str(v)))
            if isinstance(ob, h5py.Dataset) and ob.dtype.kind in 'OSU' and ob.size <= 100000:
                arr = np.asarray(ob[()]).ravel()
                for v in arr:
                    vals.append((name, v.decode('utf-8', 'replace') if isinstance(v, bytes) else str(v)))
        f.visititems(visit)
    return vals


def scan_tree(root: str, tokens=()):
    tokens = [t.lower() for t in tokens if len(t) >= 3]
    finds = []
    n_files = 0
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in ('.git', '.nemar', '.datalad')]
        for name in dns + fns:
            rel = os.path.relpath(os.path.join(dp, name), root)
            for k in scan_text(name, tokens):
                finds.append({'file': rel, 'where': 'name', 'kind': k})
        for fn in fns:
            p = os.path.join(dp, fn)
            rel = os.path.relpath(p, root)
            n_files += 1
            low = fn.lower()
            try:
                if low.endswith(TEXT_EXT) or fn in ('README', 'CHANGES', 'LICENSE'):
                    with open(p, 'rb') as fh:
                        txt = fh.read(50_000_000).decode('utf-8', 'replace')
                    if low.endswith('.tsv'):
                        # numeric cells (onsets, samples, values) are data, not text: scan only non-numeric cells
                        cells = []
                        for line in txt.splitlines():
                            for c in line.split('\t'):
                                try:
                                    float(c)
                                except ValueError:
                                    cells.append(c)
                        txt = '\t'.join(cells)
                    for k in scan_text(txt, tokens):
                        finds.append({'file': rel, 'where': 'text', 'kind': k})
                elif low.endswith(('.snirf', '.h5', '.hdf5', '.nwb')):
                    for loc, v in _h5_strings(p):
                        for k in scan_text(v, tokens):
                            finds.append({'file': rel, 'where': 'h5:' + loc, 'kind': k})
            except Exception as ex:  # noqa: BLE001 - an unreadable file is a finding, not a pass
                finds.append({'file': rel, 'where': 'read', 'kind': 'unreadable:' + type(ex).__name__})
    return {'n_files': n_files, 'n_findings': len(finds), 'findings': finds}


def main(argv=None):
    a = argv or sys.argv[1:]
    toks = []
    if '--tokens' in a:
        tf = a[a.index('--tokens') + 1]
        toks = [x.strip() for x in open(tf, encoding='utf-8') if x.strip()]
    res = scan_tree(a[0], toks)
    with open(a[1], 'w') as f:
        json.dump(res, f, indent=1)
    kinds = {}
    for x in res['findings']:
        kinds[x['kind']] = kinds.get(x['kind'], 0) + 1
    print(f"FNIRS_PRIVACY_FINDINGS {res['n_findings']} files={res['n_files']} kinds={kinds}")
    return 0


if __name__ == '__main__':
    sys.exit(main())

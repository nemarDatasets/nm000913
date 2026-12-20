"""Review packet for one converted dataset (input to the per-dataset code review) + lane status snapshot.

Usage: python -m fnirs_bids.packet <R6> [--loop SECONDS --until EPOCH]
For every R6<PATH_TO_DATA> whose STATE ends with 'gated_ok' or 'gate_failed' and whose packet is missing or older than the
 gate report and writes review artifacts under the configured output directory. It also refreshes the status snapshot
 (id, state, subjects, hours,
files, bytes, validator errors, privacy findings, roundtrip ok/n, review verdict, nemar id).
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
import time


def _read(p, n=4000):
    try:
        with open(p, encoding='utf-8', errors='replace') as f:
            return f.read(n)
    except OSError:
        return ''


def _last_state(w):
    t = _read(os.path.join(w, 'STATE'), 200000).strip().splitlines()
    st = [x for x in t if ' STATE ' in x]
    return st[-1].split(' STATE ')[-1].strip() if st else (t[-1][:80] if t else 'none')


def _first(globpat):
    g = sorted(glob.glob(globpat))
    return g[0] if g else None


def packet(r6, pid, plan):
    w = os.path.join(r6, 'work', pid)
    b = os.path.join(w, 'bids')
    g = json.load(open(os.path.join(w, 'conv', 'gate_report.json')))
    rep = json.load(open(os.path.join(w, 'conv', 'conversion_report.json')))
    snap = None
    try:
        snap = json.load(open(os.path.join(b, 'code', 'summary.json'))).get('converter_commit')
    except Exception:  # noqa: BLE001
        pass
    L = [f'# Review packet: {pid}', '']
    L.append(f"- cid: {plan.get('cid')} | family: {plan.get('family')} | census format: {plan.get('format')} | "
             f"device: {plan.get('device')} | licence: {plan.get('licence')} | census hours {plan.get('hours')} | "
             f"census participants {plan.get('participants')}")
    L.append(f'- BIDS tree: {b}')
    L.append(f'- converter snapshot: {r6}/code/{snap}/scripts/fnirs_bids (commit {snap})')
    cfgp = os.path.join(r6, 'code', str(snap), 'scripts', 'fnirs_bids', 'configs', pid + '.json')
    L.append(f"- dataset config: {cfgp if os.path.exists(cfgp) else 'none (template defaults)'}")
    L.append('')
    L.append('## Gate report')
    L.append('```json')
    L.append(json.dumps({k: g[k] for k in g if k not in ('cid',)}, indent=1)[:6000])
    L.append('```')
    recs = rep['recordings']
    L.append('## Conversion report summary')
    L.append(f"- selected format {rep['format']}; formats seen {rep['formats_seen']}; selected {rep['n_selected']}; "
             f"ok {rep.get('n_ok')}; fail {rep.get('n_fail')}; subjects {rep.get('subjects')} (census measured "
             f"{rep.get('subjects_census')}); hours {rep.get('hours')}; subject rules {rep.get('subject_rules')}")
    errs = rep.get('errors') or []
    L.append(f'- errors: {len(errs)}')
    for e in errs[:10]:
        L.append(f"  - rec {e['i']}: {e['error'][:300]}")
    keys = ['bids', 'n_times_src', 'n_times_out', 'n_ch_src', 'data_exact', 'time_equal', 'events_src', 'events_tsv',
            'events_from', 'fs', 'duration_s', 'pos_dim', 'mne_ok', 'edits', 'notes', 'types', 'optodes_differ_from_first_run']
    L.append('- first and last recordings (of %d):' % len(recs))
    for r in (recs[:3] + recs[-2:]) if len(recs) > 5 else recs:
        L.append('  - ' + json.dumps({k: r.get(k) for k in keys if k in r})[:900])
    agg = {}
    for r in recs:
        for k in ('data_exact', 'time_equal', 'mne_ok', 'optodes_differ_from_first_run'):
            agg[k] = agg.get(k, 0) + bool(r.get(k))
        agg['pos_dim_' + str(r.get('pos_dim'))] = agg.get('pos_dim_' + str(r.get('pos_dim')), 0) + 1
        agg['events_from_' + str(r.get('events_from'))] = agg.get('events_from_' + str(r.get('events_from')), 0) + 1
    L.append(f'- aggregates over recordings: {agg}')
    L.append('')
    files = sorted(os.listdir(b))
    subs = [f for f in files if f.startswith('sub-')]
    if subs:
        for dp, dns, fns in os.walk(os.path.join(b, subs[0])):
            files += [os.path.relpath(os.path.join(dp, fn), b) for fn in fns]
    L.append(f"## Tree (top level + first subject; tree total {g.get('files')} files)")
    L += ['- ' + f for f in files[:25]]
    L.append('')
    for name in ('dataset_description.json', 'participants.tsv', 'participants.json', 'README'):
        L.append(f'## {name}')
        L.append('```')
        L.append(_read(os.path.join(b, name), 7000 if name == 'README' else 2500))
        L.append('```')
    s0 = _first(os.path.join(b, 'sub-*', '**', '*_nirs.json').replace('**', '*')) or _first(os.path.join(b, 'sub-*', '*', '*', '*_nirs.json'))
    if s0:
        base = s0[: -len('_nirs.json')]
        sub_dir = os.path.dirname(s0)
        for suf in ('_nirs.json', '_channels.tsv', '_events.tsv'):
            L.append(f'## sample {os.path.relpath(base + suf, b)}')
            L.append('```')
            L.append(_read(base + suf, 1500))
            L.append('```')
        for p in sorted(glob.glob(os.path.join(sub_dir, '*_optodes.tsv')))[:1] + sorted(glob.glob(os.path.join(sub_dir, '*_coordsystem.json')))[:1]:
            L.append(f'## sample {os.path.relpath(p, b)}')
            L.append('```')
            L.append(_read(p, 1500))
            L.append('```')
    out = os.path.join(r6, 'reviews', 'packets', pid + '.md')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + '.tmp', 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    os.replace(out + '.tmp', out)


def verdict(r6, pid):
    t = _read(os.path.join(r6, 'reviews', pid + '.md'), 400000)
    for line in t.splitlines():
        s = line.strip().strip('*').strip()
        if s.upper().startswith('VERDICT'):
            for v in ('PASS', 'FIX', 'BLOCK'):
                if v in s.upper():
                    return v
    return 'pending' if not t else 'unparsed'


def once(r6):
    plan = {r['id']: r for r in csv.DictReader(open(os.path.join(r6, 'plan', 'plan.tsv')), delimiter='\t')}
    rows = []
    for w in sorted(glob.glob(os.path.join(r6, 'work', '*'))):
        pid = os.path.basename(w)
        if pid not in plan:
            continue
        st = _last_state(w)
        g = {}
        gp = os.path.join(w, 'conv', 'gate_report.json')
        if os.path.exists(gp):
            try:
                g = json.load(open(gp))
            except Exception:  # noqa: BLE001
                g = {}
        pk = os.path.join(r6, 'reviews', 'packets', pid + '.md')
        allowed = set(_read(os.path.join(r6, 'ALLOWED_SNAPS'), 10000).split())
        try:
            cur = json.load(open(os.path.join(w, 'bids', 'code', 'summary.json'))).get('converter_commit', '')
        except Exception:  # noqa: BLE001
            cur = ''
        if g and st == 'gated_ok' and cur in allowed and (not os.path.exists(pk) or os.path.getmtime(pk) < os.path.getmtime(gp)):
            try:
                packet(r6, pid, plan[pid])
            except Exception as ex:  # noqa: BLE001
                print('PACKET_FAIL', pid, type(ex).__name__, str(ex)[:200], flush=True)
        dep = _read(os.path.join(w, 'deposit', 'fnirs_deposit.status'), 2_000_000).strip().splitlines()
        snapc, rules, scen = '', '', ''
        try:
            snapc = json.load(open(os.path.join(w, 'bids', 'code', 'summary.json'))).get('converter_commit', '')
        except Exception:  # noqa: BLE001
            pass
        rp = os.path.join(w, 'conv', 'conversion_report.json')
        if g and os.path.exists(rp):
            try:
                rj = json.load(open(rp))
                rules = ','.join(f'{k}:{v}' for k, v in (rj.get('subject_rules') or {}).items())
                scen = rj.get('subjects_census') or ''
            except Exception:  # noqa: BLE001
                pass
        rows.append([pid, st, g.get('subjects', ''), g.get('hours', ''), g.get('files', ''), g.get('bytes', ''),
                     (g.get('validator') or {}).get('errors', ''), (g.get('privacy') or {}).get('findings', ''),
                     f"{(g.get('roundtrip') or {}).get('ok', '')}/{(g.get('roundtrip') or {}).get('n', '')}",
                     verdict(r6, pid), _read(os.path.join(w, 'NEMAR_ID'), 50).strip(),
                     (dep[-1][:160] if dep else ''), snapc, rules, scen,
                     ';'.join(k for k in ((g.get('validator') or {}).get('codes') or {}) if k.startswith('error'))])
    out = os.path.join(r6, 'status_snapshot.tsv')
    with open(out + '.tmp', 'w') as f:
        f.write('\t'.join(['id', 'state', 'subjects', 'hours', 'files', 'bytes', 'val_err', 'privacy', 'rt',
                           'review', 'nemar_id', 'deposit_last', 'snap', 'subject_rules', 'subjects_census',
                           'val_codes']) + '\n')
        for r in rows:
            f.write('\t'.join(str(x) for x in r) + '\n')
    os.replace(out + '.tmp', out)
    print(time.strftime('%H:%M:%S'), 'snapshot', len(rows), flush=True)


def main(argv=None):
    a = argv or sys.argv[1:]
    r6 = a[0]
    if '--loop' in a:
        step = int(a[a.index('--loop') + 1])
        until = float(a[a.index('--until') + 1]) if '--until' in a else time.time() + 12 * 3600
        stop = a[a.index('--stop') + 1] if '--stop' in a else 'STOP_PACKETS'
        while time.time() < until and not os.path.exists(os.path.join(r6, stop)):
            once(r6)
            time.sleep(step)
    else:
        once(r6)
    return 0


if __name__ == '__main__':
    sys.exit(main())

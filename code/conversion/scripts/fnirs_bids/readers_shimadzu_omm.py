"""Shimadzu LABNIRS .OMM binary recordings into the Recording model (no Shimadzu software).

Layout read from the files themselves (5 Nov 2026, lane facts/fr, doi:10.60600/yu/yd0kxw; evidence in
R6/facts/fr/FORMAT.md). Big-endian throughout.

* header: strings with uint32 length prefixes (file name, probe .inf file, C:\\fNIRS\\... folders, start date
  'YYYY/MM/DD hh:mm:ss', subject ID twice); a table ``uint32 3, uint32 n_emitters`` followed by 3 x n_emitters
  float64 = the measured wavelength of each emitter at each of the three wavelengths (nm); padding with 0x20
  (space) fill up to the data block.
* data block (after the last run of 0x20 fill): records of 18 + 8*nch bytes:
  float64 time (s from start), 8 bytes mark/status (byte 1 = mark code, 0 = none), uint16 nch, then per channel
  4 uint16: one small value (0-~20, unidentified, not written) followed by three light-intensity values, read as
  the three wavelengths in the order of the header wavelength table (780 / 805 / 830 nm nominal).

Channels: channel k (1-based, the Shimadzu channel number) -> S<k>_D<k> (as readers_vendor.read_shimadzu_txt, the
probe .inf with the emitter/detector of each channel is not in the release); a channel is written when any of its
intensities is non-zero. Data type: raw CW amplitude (detector counts, unit not stated).
"""
from __future__ import annotations

import re
import struct

import numpy as np

from .model import CW_AMPLITUDE, Channel, Recording, Stim

NOMINAL = (780.0, 805.0, 830.0)


def _strings(b: bytes, end: int):
    out, i = [], 0
    while i < end - 4:
        n = struct.unpack('>I', b[i:i + 4])[0]
        if 3 <= n <= 300 and i + 4 + n <= end:
            s = b[i + 4:i + 4 + n]
            if all(32 <= c < 127 for c in s):
                out.append((i, s.decode('ascii')))
                i += 4 + n
                continue
        i += 1
    return out


def wavelength_table(b: bytes, limit: int):
    """Find ``uint32 3, uint32 n`` followed by 3*n float64 all within 600-1000 nm -> (n, array (3, n))."""
    for m in re.finditer(rb'\x00\x00\x00\x03\x00\x00\x00([\x01-\xff])', b[:limit]):
        n = m.group(1)[0]
        o = m.start() + 8
        if o + 24 * n > limit:
            continue
        a = np.array(struct.unpack(f'>{3 * n}d', b[o:o + 24 * n])).reshape(3, n)
        if np.all((a > 600) & (a < 1000)) and np.all(np.diff(np.median(a, axis=1)) > 0):
            return n, a
    return 0, None


def find_data_start(b: bytes):
    """Data start = end of the last >= 4096-byte run of 0x20 fill before a record whose time is 0.0 and whose
    channel count makes the remaining bytes a whole number of records. -> (offset, nch, record size)."""
    runs = [m.end() for m in re.finditer(rb' {4096,}', b)]
    for s in reversed(runs):
        if s + 18 > len(b):
            continue
        t0 = struct.unpack('>d', b[s:s + 8])[0]
        nch = struct.unpack('>H', b[s + 16:s + 18])[0]
        rs = 18 + 8 * nch
        if t0 == 0.0 and nch and (len(b) - s) % rs == 0:
            return s, nch, rs
    raise ValueError('OMM data block not found (no 0x20 fill followed by a t=0 record that tiles the file)')


def read_shimadzu_omm(path) -> Recording:
    b = open(path, 'rb').read()
    s, nch, rs = find_data_start(b)
    n = (len(b) - s) // rs
    dt = np.dtype([('t', '>f8'), ('mark', 'u1', (8,)), ('nch', '>u2'), ('v', '>u2', (nch, 4))])
    rec = np.frombuffer(b[s:s + n * rs], dt)
    if np.any(rec['nch'] != nch):
        raise ValueError('channel count changes inside the OMM data block')
    t = rec['t'].astype(float)
    if np.any(np.diff(t) <= 0):
        raise ValueError('OMM time stamps not increasing')
    v = rec['v'].astype(float)
    ne, wtab = wavelength_table(b, s)
    wl = [float(x) for x in NOMINAL]
    chans, cols = [], []
    active = [k for k in range(nch) if np.any(v[:, k, 1:] != 0)]
    for k in active:
        for w in range(3):
            chans.append(Channel(source=k + 1, detector=k + 1, wavelength=w + 1, data_type=CW_AMPLITUDE))
            cols.append(v[:, k, 1 + w])
    data = np.column_stack(cols) if cols else np.zeros((n, 0))
    marks = rec['mark'][:, 1].astype(int)
    stims = []
    for c in sorted(set(marks[marks != 0].tolist())):
        on = t[marks == c]
        stims.append(Stim(str(c), np.column_stack([on, np.zeros(len(on)), np.ones(len(on))]), duration_known=False))
    hs = _strings(b, min(s, 4096))
    r = Recording(data, t, chans, wl, n_sources=nch, n_detectors=nch, stims=stims, source_format='shimadzu_omm')
    r.meta['ManufacturerName'] = 'Shimadzu'
    r.meta['_omm'] = {'data_offset': s, 'record_bytes': rs, 'n_channels_file': nch, 'n_active': len(active),
                      'n_emitters': ne, 'strings': [x for _, x in hs][:8],
                      'wavelength_medians': (np.median(wtab, axis=1).tolist() if wtab is not None else None),
                      'wavelength_range': ([wtab.min(axis=1).tolist(), wtab.max(axis=1).tolist()]
                                           if wtab is not None else None),
                      'sample_period_s': float(np.median(np.diff(t))) if n > 1 else None}
    # subject IDs / file names in the header are identifying: report as forbidden tokens, never written
    r.meta['_forbidden'] = [x for _, x in hs if not x.startswith('C:') and not re.match(r'^\d{4}/', x)]
    r.notes.append(f'Shimadzu OMM binary: {n} records of {rs} bytes at offset {s}; {len(active)} of {nch} channels '
                   'carry light; three raw intensities per channel written as CW amplitude (unit not stated); '
                   'wavelengths = nominal 780/805/830 nm, the header table gives the measured per-emitter values '
                   f'(medians {[round(x, 1) for x in np.median(wtab, axis=1)] if wtab is not None else "n/a"} nm); '
                   'source/detector = Shimadzu channel number (probe .inf not in the release)')
    r.validate()
    return r

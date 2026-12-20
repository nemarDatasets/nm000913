"""Artinis OxySoft .oxy3 / .oxy4 / .oxy5 recordings into the Recording model (no OxySoft, no MATLAB p-code).

Layout is read directly from each recording file; the parser does not depend on a machine-specific layout note:

* bytes 0-3: magic ``OXY3`` / ``OXY4`` / ``OXY5``; uint32 LE at byte 8 = header length H.
* oxy3: header = UTF-16-LE XML at byte 20 (H bytes); then data blocks ``uint64 length, uint64 block type`` + raw
  records, uncompressed. Record = nRx*nTx uint16 (receiver-major) + uint32 time stamp (ms).
* oxy4 / oxy5: header at byte 28 (oxy5: zlib-compressed); then blocks ``uint64 compressed length, uint64 block id,
  uint32`` + one zlib stream; the file ends with a block index and its uint64 offset (ignored here).
  Record = uint32 sample counter + optical values + nADC float32 (auxiliary ADC channels, header AdChName).
  Optical values per device (header ``Device``; nRx/nTx are totals over devices) as [rx][tx]:
  - uint16 counts (oxy4; APD BitSize 16);
  - float32 (oxy5): native OxySoft 3.15 files store log10(2^BitSize / counts) - unused pairs hold exactly
    BitSizeODOffset = log10(2^16) = 4.81648 (count 1). The reader returns counts = 10**(BitSizeODOffset - value),
    so every Artinis file yields NIRSCWAMPLITUDE in ADC counts.
  - OxyFileConvert oxy5 (``DatablockStructure``): float32 per [rx][tx] of one device; NirsData entries list the
    used pairs. Same log10(2^16 / counts) quantity (values saturate at 4.81647); the header has no APD element, the
    16-bit offset is used.
* lasers: header ``Laser ID=k`` with ``Wavelength`` (measured, nm); per device two lasers per transmitter optode
  (``TX<n>-1`` / ``TX<n>-2`` in OxyFileConvert names), laser k of device d -> transmitter optode k//2 + 1 of d.
* events: header ``Event`` elements (``Time`` = sample index, ``Name``).

Channels: a (rx, laser) pair is a channel when its counts are not the 'no light / not measured' fill value in any
sample (oxy4 19265 = 0x4B41 seen on every unused pair; oxy5 4.81648; OxyFileConvert 0.0) or, for OxyFileConvert,
when DatablockStructure lists it. Source = transmitter optode (numbered over devices), detector = receiver (over
devices), wavelength = nominal value of the laser (rounded to the nearest of the device's nominal pair, see
`nominal_wavelengths`). Positions: OxySoft optode templates (``optodetemplates.xml``) are not in oxy3/oxy4 files,
so no positions are written; oxy5 templates give 2-D grid positions only (not written either).
"""
from __future__ import annotations

import io
import re
import struct
import warnings
import zipfile
import zlib
from xml.etree import ElementTree as ET

import numpy as np

from .model import CW_AMPLITUDE, Channel, Recording, Stim

FILL_OXY4 = 19265          # 0x4B41: value of every unmeasured rx/laser pair in the oxy4 files read
BIT_OD_OFFSET = 4.81648    # log10(2**16), header APD BitSizeODOffset


def _open_bytes(path) -> bytes:
    """Read a file; '<zip>!<member>' reads a member of a zip archive (census paths of zipped releases)."""
    p = str(path)
    if '!' in p and p.split('!')[0].lower().endswith('.zip'):
        z, m = p.split('!', 1)
        with zipfile.ZipFile(z) as zf:
            return zf.read(m)
    with open(p, 'rb') as f:
        return f.read()


def _strip_ns(xml: str) -> ET.Element:
    xml = xml.rstrip('\x00')
    xml = re.sub(r'\sxmlns(:\w+)?="[^"]*"', '', xml)
    xml = re.sub(r'<(/?)om:', r'<\1', xml)
    return ET.fromstring(xml)


def parse_header(b: bytes):
    """-> (version 3/4/5, header Element, offset of the first data block)."""
    magic = b[:4]
    if magic not in (b'OXY3', b'OXY4', b'OXY5'):
        raise ValueError(f'not an Artinis oxy file (magic {magic!r})')
    ver = int(magic[3:4])
    hl = struct.unpack('<I', b[8:12])[0]
    start = 20 if ver == 3 else 28
    raw = b[start:start + hl]
    if raw[:2] in (b'x\x9c', b'x\x01', b'x\xda'):
        raw = zlib.decompress(raw)
    return ver, _strip_ns(raw.decode('utf-16-le')), start + hl


def _txt(root, tag, default=None):
    e = root.find(tag)
    return e.text if e is not None and e.text is not None else default


def header_facts(root) -> dict:
    """Recording facts as written by OxySoft (strings kept verbatim for evidence)."""
    # global laser index = position in (Stack, ID) order: multi-device oxy5 numbers lasers per device (Stack = device)
    lz = sorted(((int(e.get('Stack', 0)), int(e.get('ID')), float(_txt(e, 'Wavelength'))) for e in root.findall('Laser')))
    lasers = [(k, w) for k, (_, _, w) in enumerate(lz)]
    devs = [dict(e.attrib) for e in root.findall('Device')]
    fs = _txt(root, 'SampleRate')
    st = _txt(root, 'SampleTime')
    return {
        'application': _txt(root, 'Application'), 'version': _txt(root, 'Version'),
        'sample_rate': float(fs) if fs else (1.0 / float(st) if st else None),
        'sample_rate_src': 'SampleRate' if fs else ('1/SampleTime' if st else None),
        'n_samples': int(_txt(root, 'nbSamples', '0')), 'n_rx': int(_txt(root, 'nRx', '0')),
        'n_tx': int(_txt(root, 'nTx', '0')), 'n_adc': int(_txt(root, 'nADC', '0')),
        'lasers': lasers, 'devices': devs,
        'adc_names': [_txt(e, 'Name', '') for e in sorted(root.findall('AdChName'), key=lambda e: int(e.get('ID')))],
        'dpf': [e.text for e in root.iter('DPF')],
        'template_ids': [e.text for e in root.findall('OptodeTemplateID')],
        'template_name': (root.find('OptodeTemplate').get('name') if root.find('OptodeTemplate') is not None else ''),
        'bit_od_offset': sorted({float(e.get('BitSizeODOffset')) for e in root.iter('APD') if e.get('BitSizeODOffset')}),
        'datablock': [(int(e.get('r')), int(e.get('t')), e.get('Name')) for e in root.iter('NirsData')],
        'events': [(int(e.get('Time')), _txt(e, 'Name', '')) for e in root.findall('Event')],
        'date': _txt(root, 'Date'),
    }


def _blocks(b: bytes, off: int, compressed: bool):
    """Yield the payload of each data block (decompressed for oxy4/oxy5) until the index / end."""
    n = len(b)
    while off + 16 <= n:
        ln, typ = struct.unpack('<QQ', b[off:off + 16])
        if ln == 0 or typ == 0 or off + 16 + ln > n + 4:
            break
        if compressed:
            if off + 21 > n or b[off + 20] != 0x78:   # block index (type 2, offset table) follows the last data block
                break
            d = zlib.decompressobj()
            body = d.decompress(b[off + 20:off + 20 + ln]) + d.flush()
            off = off + 20 + ln
        else:
            body = b[off + 16:off + 16 + ln]
            off = off + 16 + ln
        yield body


def nominal_wavelengths(lasers, nominal=None) -> tuple[list[float], dict]:
    """Map each laser to a nominal wavelength. `nominal` (config reader_kw, from the device spec / paper): each laser
    goes to the nearest listed value (must be within 30 nm). Without it, OxySoft devices use one short and one long
    laser per transmitter: lasers are split at 800 nm and each group is named by its median, rounded to nm.
    Returns (sorted nominal list, {laser id: nominal})."""
    nom = {}
    if nominal:
        ref = [float(x) for x in nominal]
        for i, w in lasers:
            best = min(ref, key=lambda r: abs(r - w))
            if abs(best - w) > 30:
                raise ValueError(f'laser {i} at {w} nm is > 30 nm from every nominal wavelength {ref}')
            nom[i] = best
        return sorted(set(nom.values())), nom
    short = [w for _, w in lasers if w < 800]
    long_ = [w for _, w in lasers if w >= 800]
    ms = float(np.round(np.median(short))) if short else None
    ml = float(np.round(np.median(long_))) if long_ else None
    for i, w in lasers:
        nom[i] = ms if w < 800 else ml
    return sorted(set(nom.values())), nom


def read_artinis_oxy(path, nominal_wavelengths_nm=None) -> Recording:
    b = _open_bytes(path)
    ver, root, off = parse_header(b)
    h = header_facts(root)
    nrx, ntx, nadc = h['n_rx'], h['n_tx'], h['n_adc']
    ndev = max(1, len(h['devices']))
    fileconvert = bool(h['datablock'])
    if fileconvert:
        ndev = 1
    if nrx % ndev or ntx % ndev:
        raise ValueError(f'nRx {nrx} / nTx {ntx} not divisible by {ndev} devices')
    const_note = None
    if ver == 3:
        body = b''.join(_blocks(b, off, False))
        dt = np.dtype([('v', '<u2', (nrx * ntx,)), ('t', '<u4')])
        n = len(body) // dt.itemsize
        rec = np.frombuffer(body[:n * dt.itemsize], dt)
        opt = rec['v'].astype(float).reshape(n, nrx, ntx)
        counter = None
        stamps_ms = rec['t'].astype(float)
        adc = np.zeros((n, 0))
        fill = None
    else:
        body = b''.join(_blocks(b, off, True))
        rx_d, tx_d = nrx // ndev, ntx // ndev
        # value type from the record size: uint16 (oxy4) or float32 (oxy5)
        n16 = 4 + 2 * rx_d * tx_d * ndev + 4 * nadc
        n32 = 4 + 4 * rx_d * tx_d * ndev + 4 * nadc
        if len(body) % n16 == 0 and len(body) // n16 == h['n_samples']:
            vt, rs = '<u2', n16
        elif len(body) % n32 == 0 and len(body) // n32 == h['n_samples']:
            vt, rs = '<f4', n32
        else:
            raise ValueError(f'oxy{ver}: {len(body)} decompressed bytes do not fit {h["n_samples"]} records of '
                             f'{n16} (uint16) or {n32} (float32) bytes')
        dt = np.dtype([('c', '<u4'), ('v', vt, (ndev, rx_d, tx_d)), ('a', '<f4', (nadc,))])
        rec = np.frombuffer(body, dt)
        n = len(rec)
        counter = rec['c'].astype(np.int64)
        stamps_ms = None
        adc = rec['a'].astype(float)
        v = rec['v'].astype(float)
        if vt == '<f4' and not fileconvert:
            off_od = h['bit_od_offset'][0] if h['bit_od_offset'] else None
            if off_od is None:
                raise ValueError('float32 oxy data without APD BitSizeODOffset')
            fill = off_od
            v = np.where(np.isclose(v, off_od, atol=1e-5), np.nan, 10.0 ** (off_od - v))
        elif vt == '<f4':
            # OxyFileConvert: same log10(2^16 / counts) values (their maximum over the release is 4.81647 = log10(2^16),
            # the native-file fill); the header has no APD element, the 16-bit offset of the native files is used
            fill = 0.0
            v = np.where(v == 0.0, np.nan, 10.0 ** (BIT_OD_OFFSET - v))
        else:
            fill = FILL_OXY4
            v = np.where(v == FILL_OXY4, np.nan, v)
            # OxySoft 3.2.20 oxy4 files (mendeley_xd9zr7hh3z) do not write the fill value: their unmeasured pairs
            # hold one constant count for the whole recording (108 of 154 pairs in 'couple 23.oxy4', std 0), while
            # every measured pair varies. A pair whose finite values never change is treated as not measured.
            if n > 1:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)   # all-NaN (fill-only) pairs
                    const = np.nanmax(v, axis=0) == np.nanmin(v, axis=0)
                n_const = int(np.sum(const))
                if n_const:
                    v = np.where(const[None], np.nan, v)
                    const_note = (f'{n_const} receiver/laser pair(s) hold one constant value over all {n} samples '
                                  '(not measured; OxySoft wrote no fill value) and are not written')
        # (n, dev, rx_d, tx_d) -> (n, nrx, ntx) with block-diagonal device blocks; cross-device pairs = nan
        opt = np.full((n, nrx, ntx), np.nan)
        for d in range(ndev):
            opt[:, d * rx_d:(d + 1) * rx_d, d * tx_d:(d + 1) * tx_d] = v[:, d]
    # channels
    lasers = h['lasers']
    if len(lasers) != ntx:
        raise ValueError(f'{len(lasers)} Laser elements for nTx {ntx}')
    wl_list, nom = nominal_wavelengths(lasers, nominal_wavelengths_nm)
    if fileconvert:
        used = {(r, t) for r, t, _ in h['datablock']}
    else:
        used = {(r, t) for r in range(nrx) for t in range(ntx) if np.any(np.isfinite(opt[:, r, t]))}
    # a source is a laser pair (t = 2s, 2s+1, two wavelengths): a receiver/source pair with only one measured laser
    # (the other unmeasured or constant over the recording) cannot form an fNIRS channel pair; it is left out
    half = {(r, t) for (r, t) in used if (r, t ^ 1) not in used}
    if half:
        used -= half
        notes_pre = [f'{len(half)} receiver/laser value(s) whose partner laser of the same source is not measured '
                     'are left out (a channel needs both wavelengths)']
    else:
        notes_pre = []
    chans, cols = [], []
    for r in range(nrx):
        for t in sorted(t for (rr, t) in used if rr == r):
            chans.append(Channel(source=t // 2 + 1, detector=r + 1, wavelength=wl_list.index(nom[t]) + 1,
                                 data_type=CW_AMPLITUDE))
            cols.append(opt[:, r, t])
    data = np.column_stack(cols) if cols else np.zeros((n, 0))
    fs = h['sample_rate']
    time = np.arange(n) / fs
    notes = list(notes_pre)
    if const_note:
        notes.append(const_note)
    if counter is not None:
        gaps = int(np.sum(np.diff(counter) != 1))
        if gaps:
            notes.append(f'{gaps} gap(s) in the file sample counter (OxySoft dropped samples); the time vector is '
                         f'sample index / SampleRate as OxySoft displays it')
    if stamps_ms is not None and len(stamps_ms) > 2:
        dd = np.diff(stamps_ms)
        notes.append(f'oxy3 per-sample stamps: median step {np.median(dd):.1f} ms (SampleTime {1000 / fs:.1f} ms)')
    stims = []
    by = {}
    for ts, name in h['events']:
        by.setdefault(name or 'event', []).append(ts / fs)
    for name, on in sorted(by.items()):
        a = np.array(sorted(on))
        stims.append(Stim(name, np.column_stack([a, np.zeros(len(a)), np.ones(len(a))]), duration_known=False))
    rec_ = Recording(data, time, chans, wl_list, n_sources=ntx // 2, n_detectors=nrx, stims=stims,
                     source_format=f'artinis_oxy{ver}')
    rec_.meta['ManufacturerName'] = 'Artinis Medical Systems'
    rec_.meta['_oxy'] = {k: h[k] for k in ('application', 'version', 'sample_rate', 'sample_rate_src', 'n_samples',
                                          'n_rx', 'n_tx', 'n_adc', 'dpf', 'template_ids', 'template_name', 'date')}
    rec_.meta['_oxy']['lasers'] = lasers
    rec_.meta['_oxy']['devices'] = h['devices']
    rec_.meta['_oxy']['fill_value'] = fill
    if ver == 5 and not fileconvert:
        notes.append('oxy5 float values are log10(2^16 / counts) (unused pairs hold BitSizeODOffset 4.81648 = '
                     'log10(2^16)); written as counts = 10^(BitSizeODOffset - value)')
    if fileconvert:
        notes.append('OxyFileConvert oxy5 float values are log10(2^16 / counts) like native oxy5 (maximum over the '
                     'release 4.81647 = log10(2^16)); written as counts = 10^(4.81648 - value); the header has no APD '
                     'BitSizeODOffset')
    notes.append(f'Artinis oxy{ver} ({h["application"]} {h["version"]}); raw light intensity per receiver/laser '
                 f'pair; wavelength = nominal of the laser group (measured per-laser values {sorted({w for _, w in lasers})} nm)')
    rec_.notes += notes
    rec_.aux = [(nm or f'adc{i + 1}', adc[:, i], '') for i, nm in enumerate(h['adc_names'][:adc.shape[1]])]
    rec_.validate()
    return rec_

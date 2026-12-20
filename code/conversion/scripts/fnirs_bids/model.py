"""In-memory model of one fNIRS recording, shared by every reader and the SNIRF writer."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# SNIRF dataType codes (SNIRF 1.1 appendix): 1 = CW amplitude, 99999 = processed (dataTypeLabel says what).
CW_AMPLITUDE = 1
PROCESSED = 99999

# BIDS channels.tsv `type` for each (dataType, dataTypeLabel).
BIDS_TYPE_BY_LABEL = {
    'dod': 'NIRSCWOPTICALDENSITY', 'od': 'NIRSCWOPTICALDENSITY',
    'hbo': 'NIRSCWHBO', 'hbr': 'NIRSCWHBR', 'mua': 'NIRSCWMUA',
}
# processed labels with no BIDS NIRS type (HbT, raw-unknown) are kept as MISC
# Units are never guessed: channels.tsv carries the SNIRF dataUnit when the source states one, else n/a
# (raw CW amplitude is device-scaled; optical density is unitless).
UNITS_BY_BIDS_TYPE = {'NIRSCWAMPLITUDE': 'n/a', 'NIRSCWOPTICALDENSITY': 'n/a', 'NIRSCWHBO': 'n/a', 'NIRSCWHBR': 'n/a',
                      'NIRSCWMUA': 'n/a', 'MISC': 'n/a'}


@dataclass
class Channel:
    source: int            # 1-based source index into probe source arrays
    detector: int          # 1-based detector index
    wavelength: int        # 1-based index into probe wavelengths; 0 for hemoglobin channels without a wavelength
    data_type: int = CW_AMPLITUDE
    data_type_label: str = ''
    data_unit: str = ''    # SNIRF measurementList/dataUnit, '' when not stated
    data_type_index: int = 0   # SNIRF dataTypeIndex (TD moments: index into probe/momentOrders)

    def bids_type(self) -> str:
        if self.data_type == CW_AMPLITUDE:
            return 'NIRSCWAMPLITUDE'
        if self.data_type == PROCESSED:
            return BIDS_TYPE_BY_LABEL.get(self.data_type_label.strip().lower(), 'MISC')
        return 'MISC'


@dataclass
class Stim:
    name: str
    data: np.ndarray       # (n, >=3): onset s, duration s, amplitude[, extra columns]
    duration_known: bool = True   # False: the source marks onsets only (Homer `s`, NIRx markers) -> events.tsv n/a


@dataclass
class Recording:
    data: np.ndarray                     # (n_time, n_channels) float64
    time: np.ndarray                     # (n_time,) seconds
    channels: list[Channel]
    wavelengths: list[float]
    n_sources: int
    n_detectors: int
    source_pos: np.ndarray | None = None     # (n_sources, 3) or (n_sources, 2); None when the file has none
    detector_pos: np.ndarray | None = None
    pos_dim: int = 0                         # 3, 2 or 0
    length_unit: str = ''                    # unit of the positions as stated by the file ('' = not stated)
    source_labels: list[str] = field(default_factory=list)
    detector_labels: list[str] = field(default_factory=list)
    stims: list[Stim] = field(default_factory=list)
    meta: dict = field(default_factory=dict)  # free metadata (ManufacturerName, Model, ...), already screened
    source_format: str = ''
    notes: list[str] = field(default_factory=list)
    moment_orders: list[int] = field(default_factory=list)   # SNIRF probe/momentOrders (TD moments data)
    # > 0: the first n_block1 channels go to /nirs/data1, the rest to /nirs/data2 (same time vector); 0 = one block.
    # Used to keep HbT out of data1 (MNE reads data1 only and refuses HbT) without dropping it (config hbt_separate_block)
    n_block1: int = 0
    # SNIRF /nirs/auxN groups written next to the data, on the data time vector: (name, values (n_time,), unit).
    # Used to keep source values that the converter replaced, e.g. the original stamps when the time vector is
    # rebuilt from a frame counter (config table.regular_time_from_frame)
    aux: list = field(default_factory=list)

    @property
    def n_times(self) -> int:
        return int(self.data.shape[0])

    def sampling_frequency(self) -> float:
        """1 / median sample interval; NaN when fewer than 2 samples."""
        if len(self.time) < 2:
            return float('nan')
        return float(1.0 / np.median(np.diff(self.time)))

    def is_regular(self, rtol: float = 1e-3) -> bool:
        if len(self.time) < 3:
            return True
        d = np.diff(self.time)
        med = np.median(d)
        return bool(med > 0 and np.all(np.abs(d - med) <= rtol * med + 1e-9))

    def channel_names(self) -> list[str]:
        """Unique BIDS channel names; a source that lists the same source-detector-wavelength triple twice
        (seen in Homer files converted from Hitachi MES) keeps both channels, the repeat named '<name>-2'."""
        out, seen = [], {}
        for i in range(len(self.channels)):
            n = self._base_name(i)
            seen[n] = seen.get(n, 0) + 1
            out.append(n if seen[n] == 1 else f'{n}-{seen[n]}')
        return out

    def channel_name(self, i: int) -> str:
        return self.channel_names()[i]

    def _base_name(self, i: int) -> str:
        c = self.channels[i]
        base = f'S{c.source}_D{c.detector}'
        if c.data_type == 301 and c.wavelength and self.moment_orders and 1 <= c.data_type_index <= len(self.moment_orders):
            # TD moments: the name MNE gives (<S>_<D> <wavelength> moment<order>), so channels.tsv matches the file
            return f'{base} {int(self.wavelengths[c.wavelength - 1])} moment{int(self.moment_orders[c.data_type_index - 1])}'
        if c.wavelength and c.bids_type() in ('NIRSCWAMPLITUDE', 'NIRSCWOPTICALDENSITY', 'NIRSCWMUA', 'MISC') \
                and not c.data_type_label.strip().lower().startswith('hb'):
            return f'{base} {int(self.wavelengths[c.wavelength - 1])}'
        lab = c.data_type_label.strip() or c.bids_type()
        return f'{base} {lab.lower()}'

    def validate(self) -> None:
        """Structural invariants every writer relies on; raises ValueError."""
        if self.data.ndim != 2:
            raise ValueError(f'data must be 2-D, got {self.data.shape}')
        if self.data.shape[0] != len(self.time):
            raise ValueError(f'{self.data.shape[0]} samples but {len(self.time)} time points')
        if self.data.shape[1] != len(self.channels):
            raise ValueError(f'{self.data.shape[1]} columns but {len(self.channels)} channels')
        if len(self.time) > 1 and not np.all(np.diff(self.time) > 0):
            raise ValueError('time vector is not strictly increasing')
        for c in self.channels:
            if not (1 <= c.source <= self.n_sources and 1 <= c.detector <= self.n_detectors):
                raise ValueError(f'channel S{c.source}_D{c.detector} outside {self.n_sources}x{self.n_detectors}')
            if c.wavelength and not 1 <= c.wavelength <= len(self.wavelengths):
                raise ValueError(f'wavelength index {c.wavelength} outside {len(self.wavelengths)}')
        names = [self._base_name(i) for i in range(len(self.channels))]
        ndup = len(names) - len(set(names))
        if ndup and not any(n.startswith('duplicate channel') for n in self.notes):
            self.notes.append(f'duplicate channel: {ndup} channel(s) repeat a source-detector-wavelength triple of the '
                              'source measurement list; kept, BIDS name suffixed -2')

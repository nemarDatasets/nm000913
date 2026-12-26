[![DOI](https://img.shields.io/badge/DOI-10.82901%2Fnemar.nm000913-blue)](https://doi.org/10.82901/nemar.nm000913)

# Dataset for: Hamann, Anneke &amp; Carstengerdes, Nils. Assessing the development of mental fatigue during simulated flights with concurrent EEG-fNIRS measurement. (in preparation) [fNIRS subset]

## Overview

BIDS-NIRS (`BIDS 1.10.0`, `DatasetType: raw`, SNIRF 1.1) conversion of `31` subjects and `31` SNIRF recordings from the PsychArchives data deposit (`https://doi.org/10.23668/psycharchives.8306`, `CC-BY-SA-4.0`), accompanying the published *Scientific Reports* study (`https://doi.org/10.1038/s41598-023-31264-w`). Each recording has `50` channels (`25` source-detector pairs) sampled at `10.17 Hz` (`10.1725 Hz` in sidecars).

- **Cohort and recordings (`31` of `31` participants, `31` SNIRF recordings, `49.79` hours):** Converts all `31` participant fNIRS recordings from the upstream MATLAB release (`raw_MF`, `31` `nirs.core.Data` objects acquired on a NIRx NIRSport2 at `10.17 Hz` (`10.1725 Hz` in sidecars), rounded to `10 Hz` in the paper). Each SNIRF file preserves all `50` continuous-wave light-intensity channels (`NIRSCWAMPLITUDE`, `units: n/a`), corresponding to `25` source-detector pairs (`8` sources and `15` detector indices: `17` long-distance pairs across detectors `1–7` plus `8` short-distance pairs across detectors `8–15`) measured at `760.0` nm and `850.0` nm.
- **Omitted upstream files:** Companion EEG recordings, behavioural/questionnaire tables (`behavioural_subjective.csv`, SPSS `.sav`), and raw MATLAB container files from the upstream PsychArchives deposit are not included in this BIDS-NIRS repository and remain available at `https://doi.org/10.23668/psycharchives.8306`.

## Experiment

The study induced mental fatigue through time on task (within-subject design) in a simulated cruise flight of about 90 minutes on an A321 cockpit simulator (X-Plane 11) at DLR Braunschweig. It had 16 blocks (`b1`–`b16`) of about three minutes each. In every block participants ran two parallel tasks of constant difficulty:

- **Monitoring:** watch the altitude on the primary flight display and correct a deviation of 40 ft or more with the vertical speed dial (one deviation per block).
- **Adapted 1-back:** on each auditory heading command, set on the heading dial the heading given one command earlier (eight commands per block).

Verbal fatigue (F-ISA) and workload (ISA) ratings followed each block, then a two-minute break. Participants (no flying experience, right-handed) gave written informed consent. The events files mark the experiment start and each block; they do not mark individual heading commands, altitude deviations, responses or ratings.

## Usage notes

Signals are raw continuous-wave intensities; convert them to optical density and haemoglobin concentration before analysis (for example with MNE-Python `mne.io.read_raw_snirf` and `mne.preprocessing.nirs`). The short-distance pairs (detectors `8–15`) can be used as nuisance regressors for superficial physiology, as the published analysis did.

## Directory layout

- `sub-MF22/` .. `sub-MF53/` (`31` subjects; `sub-MF38` is absent in the upstream deposit): Each subject directory contains `nirs/` with `*_task-flightfatigue_nirs.snirf`, `*_task-flightfatigue_nirs.json`, `*_task-flightfatigue_channels.tsv`, `*_task-flightfatigue_events.tsv`, `*_optodes.tsv`, and `*_coordsystem.json`.
- `participants.tsv` and `participants.json`: Participant demographics (`age`, `sex`, `handedness`) for all `31` subjects.
- `task-flightfatigue_events.json`: Event column descriptions and `trial_type` levels (`start` and experimental blocks `b1`–`b16`).
- `derivatives/fnirs-montage/`: Optode montage tables and QA summaries, including `montages/` and one `nirs/` directory for each subject.
- `derivatives/neuralreport/`: 4-file NeuralReport quality-control summary (`dataset_description.json`, `README.md`, `report.html`, and `summary.json`; `31 / 31` recordings loaded, `0` bad channels).
- `LICENSE`: Official NEMAR `CC-BY-SA-4.0` legal text.
- `dataset_description.json`, `CHANGES`, `README.md`: Root BIDS metadata and release notes.
- Repository support files: `.bidsignore`, `.gitattributes`, `.gitignore`, and `.nemar/metadata.json`; `.github/workflows/` contains repository automation.

The root contains exactly `31` subject directories (`sub-MF22/` through `sub-MF53/`, with `sub-MF38/` absent) and the directories `derivatives/`, `.nemar/`, and `.github/`; no `sourcedata/` directory is present. Every subject directory contains only its `nirs/` directory and the six recording sidecars listed above.

## Known issues

Two minor discrepancies between the published paper text (`10.1038/s41598-023-31264-w`) and the deposited PsychArchives fNIRS data were identified during verification; the deposited data were preserved verbatim without alteration:

1. **Detector index count:** The paper describes `8` sources, `7` long-distance detectors, and `8` short-distance channels, whereas the deposited data encode `15` detector indices (`1–7` long-distance and `8–15` short-distance, one per source).
2. **Source-detector pair count:** The paper text refers to `15` long-distance channels (Fig. 4), whereas the deposited data contain `25` source-detector pairs (`17` long-distance pairs plus `8` short-distance pairs = `50` dual-wavelength channels at `760` nm and `850` nm).

## Upstream data citation and published study

- **Upstream PsychArchives dataset (`SourceDatasets`):** Hamann, Anneke (2022). *Dataset for: Hamann, Anneke & Carstengerdes, Nils. Assessing the development of mental fatigue during simulated flights with concurrent EEG-fNIRS measurement. (in preparation)* (DataCite registered title string: `Dataset for: Hamann, Anneke &amp; Carstengerdes, Nils. Assessing the development of mental fatigue during simulated flights with concurrent EEG-fNIRS measurement. (in preparation)`). PsychArchives, Version `2022`, https://doi.org/10.23668/psycharchives.8306 (`CC-BY-SA-4.0`).
- **Published study (`ReferencesAndLinks`):** Hamann, A., & Carstengerdes, N. (2023). *Assessing the development of mental fatigue during simulated flights with concurrent EEG-fNIRS measurement*. *Scientific Reports*, 13, 4738, https://doi.org/10.1038/s41598-023-31264-w (`PMC10036528`).

## Licence and ethics status

- **Licence recorded for this deposit:** `CC-BY-SA-4.0` (Creative Commons Attribution-ShareAlike 4.0 International, matching PsychArchives `10.23668/psycharchives.8306` and covering the converted BIDS-NIRS files and `derivatives/neuralreport/`; declared in `dataset_description.json`).
- **Ethics approvals recorded in `dataset_description.json`:** `"The study was approved by the ethics commission of the German Psychological Society (DGPs)"` (quoted verbatim from Hamann & Carstengerdes, 2023, `10.1038/s41598-023-31264-w`).

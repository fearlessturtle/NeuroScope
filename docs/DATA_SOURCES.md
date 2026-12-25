# Data sources

## CSV and TSV

Spike events, one row for each spike:

```csv
timestamp_s,channel
0.015,2
0.083,7
```

Voltage with one column per channel, or with one row per sample and channel:

```csv
time,ch1,ch2        timestamp_s,channel,voltage
0.000,1.2,-0.4      0.000,1,1.2
0.001,1.4,-0.1      0.000,2,-0.4
```

- Names such as `time`, `t`, `electrode` and `channel_id` are recognised too.
- Times can be in seconds, milliseconds, microseconds or samples.
- Samples must be evenly spaced. Missing ones stay visible as gaps, which you can fill under Signal Analysis, Clean.
- A table with a `voltage`, `amplitude`, `signal` or `value` column counts as a voltage recording. For a spike list with such a column, set **File contains** to Spike events.

## NumPy

A `.npy` file with samples x channels. Enter the sampling rate, because the file does not state it. A `.npz` file exported by NeuroScope opens again with everything it contained. Files with Python objects are refused, because loading them can run code.

## EDF

All voltage channels with the most common sampling rate, converted to microvolts. BDF and discontinuous EDF+ are not supported.

## Cortical Labs CL1

See [CORTICAL_LABS.md](CORTICAL_LABS.md).

## Open Ephys

**Files.** Enter the path of a session or recording folder in Binary format, or upload it as a zip. NWB and the older `.continuous` format are not supported. Analog inputs (ADC) are left out.

**Live.**

1. Install the client: `pip install "pyzmq>=26"`.
2. Add the **ZMQ Interface** plugin to the signal chain of the Open Ephys GUI and start acquisition.
3. Choose **Open Ephys** under Data Acquisition. For another computer or port, use the Settings page.

The connection has no encryption or password, so use it only on a network you trust. NeuroScope marks the origin as unknown, because the GUI can also replay files.

## Mentalab Explore

**Files.** Open the `_ExG.csv` file that Explorepy or Explore Desktop writes.

**Live.** Explorepy needs older versions of some packages, so give it its own environment. NeuroScope runs it as a separate process.

```bash
python3.12 -m venv explorepy-env
explorepy-env/bin/pip install explorepy
export NEUROSCOPE_EXPLOREPY_PYTHON="$PWD/explorepy-env/bin/python"
python app.py
```

Windows PowerShell:

```powershell
py -3.12 -m venv explorepy-env
explorepy-env\Scripts\pip install explorepy
$env:NEUROSCOPE_EXPLOREPY_PYTHON = "$PWD\explorepy-env\Scripts\python.exe"
python app.py
```

## Synthetic data

Made under Data Acquisition, Synthetic. The true spikes, bursts, artifacts and responding channels are stored in the metadata, so you can check what the analysis finds.

## Public datasets

The catalogue under Data Acquisition lists the source, licence, size and citation of public datasets. NeuroScope contains none of them. It downloads at most one small sample, and only after you confirm its size and licence. The citation is saved next to the file.

| Dataset | Kind | Licence |
|---|---|---|
| [EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/) | EEG | Open Data Commons Attribution License 1.0 (ODC-By 1.0) |
| [Siena Scalp EEG Database](https://physionet.org/content/siena-scalp-eeg/1.0.0/) | EEG | CC BY 4.0 |
| [UC San Diego Resting State EEG Data from Patients with Parkinson's Disease](https://github.com/OpenNeuroDatasets/ds002778) | EEG | CC0 |
| [IBL Brain Wide Map](https://dandiarchive.org/dandiset/000409) | MEA | CC BY 4.0 |
| [Handwritten digit recordings from neural cultures](https://github.com/Cortical-Labs/handwritten-digit-neural-cultures) | MEA | CC BY-NC 4.0 |
| [CL1 Pong Dataset](https://zenodo.org/records/25187654) | MEA | CC BY 4.0 |
| [MEA recordings dataset](https://zenodo.org/records/14363732) | MEA | CC BY-NC 4.0 |
| [Developing cortical cultures (Wagenaar, Pine and Potter)](https://pmc.ncbi.nlm.nih.gov/articles/PMC1420316/) | MEA | No licence found |

Check the licence at the source before you use or share data. Clinical recordings can have further rules.

## The case study's recordings

**Case Study: Closing Your Eyes** uses two one-minute runs per person from the
[EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/)
(PhysioNet, Open Data Commons Attribution License 1.0): run 1 with the eyes
open and run 2 with them closed, 64 electrodes at 160 Hz in EDF+.

NeuroScope ships none of them. `python -m neuroscope case-study --download`
fetches them from PhysioNet's public storage on AWS Open Data, about 80 MB for
30 people, and refuses any file that does not match the checksum PhysioNet
publishes. The licence and the citations are written next to the files as
`SOURCE.json`.

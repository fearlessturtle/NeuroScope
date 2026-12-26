# Architecture

```
app.py                     starts the app
neuroscope/
  core/                    analysis, without hardware or interface
    recording.py           the data model shared by all sources
    signal_processing.py   filters, reference, artifacts, normalization
    cleaning.py            the processing chain of the Clean tab
    frequency.py           spectra, bands, spectrogram
    quality.py             channel quality and its reasons
    spike_analysis.py      detection, rates, intervals, bursts
    stimulus.py            responses to events
    network_analysis.py    activity matrix, network bursts
    propagation.py         who takes part in a burst, and who starts
    connectivity.py        correlation, STTC, coherence, PLV, wPLI, graphs
    dynamics.py            PCA, clusters, unusual periods
    comparison.py          recordings side by side
    experiment.py          closed-loop plans, rules and their control
    teaching.py            simulated networks that learn a game
    quantum.py             double slit and qubit
    pipeline.py            the standard analysis and its settings
    methods.py             basis, assumptions, limits, references
  integrations/            one adapter for each source
    cortical_labs/  open_ephys/  mentalab/
    sources.py             opens any file, lists all sources
    live_monitor.py        records in a background thread
    synthetic.py           data with known answers
    cortical_labs/experiment.py    runs experiments on simulators
    cortical_labs/response_model.py  a made-up network that answers pulses
    cortical_labs/quantum_program.py the double slit as a program for the CL API
    cortical_labs/learning_*.py      the learning lab in the simulator of cl-sdk
    datasets.py            catalogue of public datasets
  learning/                the Neural Learning Lab: protocols, simulated cultures, experiments, sessions
    piano/                 two networks that learn a sonata: a culture that sleeps, and one from scratch
  case_studies/            a real question, its method and its results
  visualization/           Plotly figures from results, and scene_data.py and world_data.py for three.js
  exports/                 CSV, JSON, NumPy, PNG, PDF, zip
  ui/                      Streamlit pages, look.py for styles, scenes/ for three.js, pixel.py for the cat
  __main__.py              command line
tests/  docs/
```

## Rules

1. **Analysis does not know the hardware.** `core` imports nothing from `integrations`, `exports` or `ui`. It works on arrays, tables and `Recording`.
2. **Origin travels with the data.** Each `Recording` is `synthetic`, `simulated`, `recorded` or `unknown`. Only an adapter that has it from the device or file sets `recorded`. If the source does not say, it stays `unknown`.
3. **Nothing changes in place.** Processing returns a new recording and adds a line to its `history`, which every export contains.
4. **Figures show results.** No chart holds built-in values.
5. **A `ValueError` is a message for the user.** The app shows its text. Any other exception counts as a fault, is logged, and only affects its own part of the page.

## Live recording

`LiveMonitor` runs one worker thread that opens the source, reads chunks and closes it. The page takes a snapshot every second, so a slow page does not hold up the device. Times come from the device clock.

When the connection fails, the monitor tries again 3 times. Gaps and pauses are cut out and noted as events. It keeps all spikes but only the last 30 s of signal, because 64 channels at 25 kHz fill about 6 MB per second.

The monitor is shared by all browser windows of one app, because a device has one connection.

## Experiments and demo mode

`core/experiment.py` holds the plan, the rule and the control, and knows no
hardware. `integrations/cortical_labs/experiment.py` runs a plan, either on
NeuroScope's response model or inside the cl-sdk simulator, which it starts in
a separate process so that it cannot disturb a live recording. It holds the
only calls to `stim()` that NeuroScope makes, and each one is preceded by a check that
`cl.is_simulator()` is true.

`ui/state.is_demo()` is true when `NEUROSCOPE_DEMO=1`. Pages then leave out
everything that reaches the computer or the network. A new page that opens
files, downloads data or connects to a device must ask it.

## Add a page

Add it to `PAGES` in `ui/shell.py`, and to `PLACES` in `ui/explain.py` with its question, what it shows, an everyday comparison and what not to conclude. The 3D world, **What Everything Means** and Pixel the cat take their texts from there. What Pixel says about a chart or a number is in `THINGS` in `ui/pixel.py`, by the start of its title.

## Add a data source

- **A file format:** write a function that returns a `Recording`, and add its extension in `integrations/sources.py`.
- **A device:** write a class with `open`, `chunks` and `close` as in `integrations/base.py`, and add it to the Live tab in `ui/pages/acquisition.py`. Import the SDK inside `open`, so that the app starts without it.

Keep everything the source says in `source_metadata`.

## Older names

Modules from earlier versions, such as `neuroscope/spike_analysis.py`, only point to the new place, so older scripts keep working. `neuroscope/analysis.py` offers the functions of version 3.

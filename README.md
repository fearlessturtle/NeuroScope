# NeuroScope

NeuroScope records, analyses and visualizes neural signals. It opens recordings from the Cortical Labs CL1, Open Ephys, Mentalab Explore, EDF, CSV and NumPy, and treats them all the same way: signal cleaning, spectra, spikes, bursts, connectivity and interactive 3D views.

**[Try it in your browser](https://fearlessturtle.github.io/neuroscope/)**, with nothing to install.

You need no hardware to try it. NeuroScope generates synthetic recordings with known spikes and links, and the CL SDK includes a simulator. **The app marks every recording as synthetic, simulated, recorded or of unknown origin, on every page and in every export.**

![The 3D world: a laboratory with an electrode array in the middle](docs/images/world.png)

You start in a 3D laboratory. Fly over the array, watch its spikes, and visit a place for every analysis, or take the guided tour. Pixel the cat flies beside Nova, your character, and explains what you see when you click it or press C. The columns, flashes, links, curves and the game are results. The laboratory, Nova, Pixel and the cells are drawings.

Pixel is on every other page too. Click the cat, or rest the pointer on a chart, and it says in plain words what the chart shows. Settings, Appearance turns it off.

![Pixel explains a number on the Dashboard](docs/images/pixel.png)

![A place in the world, with its explanation](docs/images/world-place.png)

![Dashboard with a synthetic 64-channel recording](docs/images/dashboard.png)

> NeuroScope is research software. It is not a medical device and must not be used for diagnosis or treatment. It is a personal portfolio project, not a product of Cortical Labs, Open Ephys or Mentalab.

## Quick start

You need **Python 3.12 or newer**.

```bash
git clone https://github.com/fearlessturtle/NeuroScope.git
cd NeuroScope
pip install -r requirements.txt
python app.py
```

The app opens at http://localhost:8501. Choose **Take the tour** for a first look, or **Simple view** for the Dashboard without 3D. **What Everything Means** explains the app in plain words, and **Guide** has three things to try.

<details>
<summary>With a virtual environment (recommended)</summary>

Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

macOS and Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

If PowerShell refuses to run the script, enter `Set-ExecutionPolicy -Scope Process RemoteSigned` first. It applies to that window only.

</details>

## What to try first

NeuroScope is for people who work with electrode recordings, or want to learn how: cultures on micro-electrode arrays, implanted probes and scalp EEG. The **Guide** page in the app leads you through three examples.

| If you want to | Do this |
|---|---|
| See an analysis whose right answer is known | **Dashboard**, *Load synthetic array*. Then look for the two groups of channels under **Neural Network Analysis** and the answering channels under **Spike Analysis**, *Response to events* |
| See a result from real people | **Case Study: Closing Your Eyes** |
| Teach a network the double-slit experiment | **Teach the Neurons**, *Start the lesson* |
| Test whether a network changes with experience | **Neural Learning Lab**, *Learning Overview* |
| Design a stimulation rule and test it | **Experiment Builder**, *Run experiment* |
| Analyse your own recording | **Data Acquisition**, *Open a file*. Check **Signal Analysis**, *Quality*, before you trust any result, then save everything under **Data Export** |

## Features

| Section | What it does |
|---|---|
| **The 3D World** | The array and its results in 3D, and the way to every page |
| **What Everything Means** | The topic from zero in ten illustrated steps, how to read each chart, and a dictionary |
| **Dashboard** | Main results, channel quality and warnings for the open recording |
| **Data Acquisition** | Live recording with start, pause, resume and stop; files; synthetic data; a catalogue of public datasets |
| **Signal Analysis** | Filters, notch, common reference, artifact removal, normalization, and a quality verdict with its reason for every channel |
| **Frequency Analysis** | Welch spectrum, FFT, power from delta to gamma, spectrogram |
| **Spike Analysis** | Detection, firing rates, intervals, bursts, waveforms, and responses to stimuli |
| **Neural Network Analysis** | Spike time tiling, correlation, coherence, phase locking and wPLI; network bursts and who starts them, lags, PCA, clusters, unusual periods |
| **3D Neural Visualization** | Activity and links on the electrode array, playback over time, network layout, live view |
| **Comparison** | Up to 8 recordings side by side, with warnings when a comparison is unfair |
| **Guide** | What NeuroScope is for, and three walkthroughs for a first session |
| **Case Study** | Alpha power with eyes open against eyes closed, in 30 people of a public dataset |
| **Teach the Neurons** | A simulated network learns a game, such as the double slit, against two control groups |
| **Neural Learning Lab** | Six experiments on plasticity with controls and statistics, four games, two networks at a piano, a history of sessions, and documents |
| **Experiment Builder** | Closed-loop rules such as "when this channel fires, stimulate that one", tried on a simulator |
| **Data Export** | CSV, JSON, NumPy, PNG, and a PDF report, each with origin, sampling rate and settings |
| **Methods and Limits** | Mathematical basis, assumptions, limits and references for every analysis |

Methods that do not suit a recording are switched off with an explanation. Scalp EEG, for example, has no spike analysis.

## A result from real recordings

Alpha power at the back of the head rises when people close their eyes. That is a [well-known effect](https://ro.uow.edu.au/hbspapers/1640), which makes it a good check of the analysis. **Case Study: Closing Your Eyes** repeats it on one minute of eyes-open and one minute of eyes-closed EEG from the first 30 people of the [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/).

Alpha power rose in **all 30 people**, by a median of **+8.8 dB** (95% interval of the median 6.4 to 11.3 dB; two-sided Wilcoxon signed-rank test, p = 2e-09), and the rise was largest at O1, Oz and O2, over the visual cortex. The page says which choices were made before the results were seen and what the study cannot show.

![Alpha power with eyes open and closed](docs/images/case-study.png)

```bash
python -m neuroscope case-study --download     # about 80 MB from PhysioNet
```

NeuroScope contains no recordings, only the values derived from them, with their licence and citations.

## The Neural Learning Lab

Can a network of nerve cells change with experience, and how would one know? The lab has six experiments: pattern recognition, associative learning, habituation, reward-based learning, synchronization, and memory and retention. Each one has a baseline, a control group, one main comparison that was fixed beforehand, and a result in plain words: *changed*, *unclear* or *no change shown*.

![A simulated network plays the double slit](docs/images/teach.png)

The **Neural Behavior Lab** lets a simulated network play. Two of the games are about quantum physics:

- **Double slit**: twelve electrons land on a screen. Is there an interference pattern, or was the path watched?
- **Unlock the qubit**: turn a qubit until a measurement will most likely say *up*, then measure.

With the settings of **Teach the Neurons**, the taught networks were right about the double slit in 59% of the first tenth of the lesson and 76% of the last. Nobody can do better than 88%. Networks with random feedback ended at 48%, and those without feedback at 49% (means of 16 networks each).

In **Neurons at the Piano**, two networks learn the opening of Beethoven's sonata op. 27 no. 2. Simulated cultures play four bars on nine keys, hear only whether a key was right, and sleep between the lessons. Next to them, a recurrent network written from scratch in NumPy learns twelve bars and composes new ones. A recording from a CL1, or any other with spikes, can choose the keys too.

![Neurons at the Piano](docs/images/piano.png)

With the default settings, right notes went from 20% to 71%. Networks with random feedback ended at 15%, and guessing gives 11% (means of 16 networks each). That sleep keeps what was learned is a rule of the model, not a finding.

- **Everything the lab runs is simulated**, and the ways in which it changes are written into it. No result is evidence about living neurons, and nothing in the network is quantum.
- Protocols can be saved as programs for the CL API, and recordings of them analysed. The programs run in the cl-sdk simulator and stop if they find a physical CL1. They have never run on one.

```bash
python -m neuroscope learn --list
python -m neuroscope learn habituation --cultures 10 --seed 1 -o results
python -m neuroscope piano -o piano.json
```

The [documents of the lab](docs/neural_learning_lab/README.md) explain neurons, plasticity, each experiment and the quantum physics from zero.

## Closed-loop experiments

The CL1 is built for two-way interaction, so NeuroScope can design that interaction and try it before anyone touches a culture. In **Experiment Builder** you set a rule, such as *when channel 27 fires, send a 1 uA pulse to channel 45*, and the app runs it twice: once as a closed loop, and once as a control that gets the same number of pulses at random times. The difference between them is the effect of the rule.

![Closed-loop experiment](docs/images/experiment.png)

- It runs on NeuroScope's own response model, or inside the **cl-sdk simulator** through the documented calls `cl.open`, `neurons.loop` and `neurons.stim`.
- **A run stops if it finds a physical CL1.** NeuroScope stimulates simulators only.
- The simulated network is invented and fitted to no data, so a result shows that the rule works as designed, not how living neurons would react.
- Every plan can be downloaded as JSON, or as a small Python program that uses only the CL API.

## Screenshots

These show synthetic data, except the live view, which shows output of the CL SDK simulator.

| | |
|---|---|
| ![Connectivity on the electrode array](docs/images/array-3d.png) | ![Connectivity matrix and network](docs/images/network.png) |
| Links between electrodes in 3D | Spike time tiling between all channels |
| ![Response to stimuli](docs/images/stimulus.png) | ![Live recording from the simulator](docs/images/live.png) |
| Population response to a stimulus | Live recording from the CL SDK simulator |

## Usage

**In the app.** Load a recording on the Dashboard or under Data Acquisition, then move through the analysis pages. Cleaning and spike detection make a new recording and leave the original as it is. Choose between open recordings in the sidebar.

**From the command line.** Analyse files without opening the app. Each file gives a PDF report and a zip with all tables, figures and metadata.

```bash
python -m neuroscope report recording.h5 -o reports
python -m neuroscope report eeg.csv --modality eeg --mains 60
python -m neuroscope sources
python -m neuroscope case-study --download
```

**From Python.**

```python
from neuroscope.core.pipeline import run_analysis
from neuroscope.integrations.synthetic import synthetic_mea

recording = synthetic_mea(duration_s=10)
result = run_analysis(recording)

print(recording.origin)                  # synthetic
print(result.values["Network bursts"])
print(result.tables["firing_rates"].head())
```

`neuroscope.integrations.sources.open_file` opens a file in the same form.

**Look.** The 3D scenes are drawn with three.js in the browser and work without internet. The world lowers its resolution on slow computers. Under Settings, Appearance you can stop the movement or go back to the looks of 6.0, 5.2 and 5.1, and `NEUROSCOPE_LOOK=living`, `modern` or `classic` makes one of them the default. Browsers without WebGL get the Plotly charts.

**As a public demo.** Demo mode leaves out devices, your files and downloads, so the app can run on a public server. See [docs/DEMO.md](docs/DEMO.md).

## Data sources

| Source | Live | Files | Checked with |
|---|---|---|---|
| Cortical Labs CL1 | Yes | `.h5` | CL SDK 1.0.1 simulator and its recordings, **not a physical CL1** |
| Open Ephys | Yes, needs `pyzmq` | Binary format | Sample recordings from open-ephys-python-tools; live with a stand-in for the GUI |
| Mentalab Explore | Yes, needs Explorepy | ExG `.csv` | Explorepy 4.5.1 replaying a file, not a device |
| EDF | | `.edf` | Compared with pyEDFlib |
| CSV, TSV, NumPy | | Yes | Automated tests |

See [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) for file layouts and set-up, and [docs/CORTICAL_LABS.md](docs/CORTICAL_LABS.md) for the CL1.

## Configuration

- Analysis defaults, such as mains frequency, frequency bands and thresholds, are on the **Settings** page. They last for the session and are saved with every export.
- `.streamlit/config.toml` sets the colours, the upload limit and the address. The app only accepts connections from your own computer, because it has no login.
- Copy `.env.example` to `.env` to give the CL simulator a fixed seed or a recording to replay.

## Architecture

```mermaid
flowchart LR
    A[CL1, Open Ephys, Explore<br>files, synthetic] --> B[integrations]
    B --> C[Recording]
    C --> D[core: analysis]
    D --> E[visualization]
    D --> F[exports]
    E --> G[ui]
    F --> G
    F --> H[command line]
```

Every source becomes one `Recording`, which keeps its origin and metadata. The analysis never sees the hardware. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains the modules and how to add a source.

## Scientific limitations

- Results are per electrode, not per neuron. NeuroScope does not sort spikes.
- Connectivity is statistical association. It shows neither synapses nor causes.
- Thresholds and verdicts are starting points, not validated limits.
- Band names such as alpha come from EEG. In cultures they only label a frequency range.
- One recording per condition cannot show an effect, so comparisons give no p-values.

[docs/METHODS.md](docs/METHODS.md) has the details and references, and [docs/LIMITATIONS.md](docs/LIMITATIONS.md) the technical limits and roadmap.

## Tests

```bash
pip install "pytest>=8" "tables>=3.10" "pyzmq>=26"
python -m pytest
```

The 722 tests check the analysis against synthetic data with known answers, open every page with normal and damaged recordings, imitate devices that disconnect, check the case study, the closed-loop rules, the lessons and the learning lab against known answers, and compare the 3D scenes with the values behind them. They passed on Linux with Python 3.12 and 3.14. They need no hardware or network.

## Licence

NeuroScope is available under the [MIT licence](LICENSE). Its dependencies have their own. The most important one is **cl-sdk, which is CC BY-NC 4.0 and does not allow commercial use**. NeuroScope runs without it: leave its line out of `requirements.txt`, and only the CL1 live connection and simulator are missing.

The app includes [three.js](https://threejs.org) (MIT) and the fonts Oxanium and JetBrains Mono (SIL Open Font License 1.1). Their licence texts are in `neuroscope/ui/scenes/web`. Nova and Pixel were drawn in code for NeuroScope and are under the same licence. See [docs/CREDITS.md](docs/CREDITS.md).

NeuroScope contains no recordings of living neurons. The only recording in the repository, `tests/data/SYNTHETIC_cl1_recording.h5`, is synthetic.

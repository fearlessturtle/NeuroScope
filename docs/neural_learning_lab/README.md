# Neural Learning Lab

The Neural Learning Lab is the part of NeuroScope that asks whether a network of nerve cells changes with experience, and how one would know. It has six experiments, four games in a virtual environment (two of them about quantum physics), a history of all sessions, and these documents.

> **Everything the lab runs is simulated.** The ways in which the simulated cultures change are written into the program. A result shows that an experiment and its analysis work. It is never evidence that living neurons have learned.

## What it is for

1. **Learn** how experiments on neural plasticity are built: baseline, control, test, rest.
2. **Plan** such an experiment, see how many cultures it needs, and find mistakes before anyone touches living cells.
3. **Analyse** recordings of real cultures in exactly the same way.

## Start

```bash
pip install -r requirements.txt
python app.py
```

Open the group **Neural Learning Lab** in the sidebar. **Learning Overview** is the first page.

| Page | What you do there |
|---|---|
| Learning Overview | See what runs, the last result, and the way to each experiment |
| Pattern Recognition | Experiment 1 |
| Associative Learning | Experiment 2 |
| Habituation | Experiment 3 |
| Reward-Based Learning | Experiment 4, a closed loop with five kinds of feedback |
| Neural Synchronization | Experiment 5 |
| Memory & Retention | Experiment 6 |
| Neural Behavior Lab | Double slit, qubit lock, navigation and pattern discrimination |
| Neurons at the Piano | Simulated cultures and a network written from scratch learn a sonata. The cultures sleep between lessons |
| Experiment History | Compare sessions, add notes, open and delete them |
| Scientific Documentation | These documents |

Press **Run the experiment** on a page. It takes seconds, and you can look at other pages meanwhile.

The same works without the app:

```bash
python -m neuroscope learn --list
python -m neuroscope learn habituation --cultures 10 --seed 1 -o results
python -m neuroscope learn reward --set "game=Double slit" --set sessions=4
```

```python
from neuroscope.learning.engine import run

session = run("habituation", cultures=10, seed=1)
print(session.verdict, session.statement)
print(session.tests)
```

## Read a result

The word above each result follows from **one** comparison, which was fixed before any data existed.

| Word | Meaning |
|---|---|
| changed | The permutation test gives p < 0.05, and the 95% interval leaves out zero |
| unclear | Only one of the two says so |
| no change shown | Neither does. This does not prove that nothing changed |
| one group only | There was no control, so nothing can be concluded |

The first check of any experiment is a culture that cannot change. Open **The simulated culture** on a page, remove everything the culture can do, and run it again. The answer should be "no change shown". Chance alone says otherwise in up to about 1 of 20 runs.

## Two modes

| | Simulator mode | Hardware mode |
|---|---|---|
| Spikes come from | NeuroScope's model of a culture, or the same model inside the simulator of cl-sdk | A recording that somebody made on a device |
| Pulses are sent by | The program, to a model | **Never by NeuroScope** |
| What the lab does | Everything | Writes the protocol as a program for the CL API, and analyses its recordings |
| Label on the page | SYNTHETIC or SIMULATED | RECORDED |

The programs stop when they find a physical CL1. They have run in the simulator of cl-sdk 1.0.1 and **never on a CL1**. See [simulator_vs_real_neurons.md](simulator_vs_real_neurons.md).

## Where sessions are kept

In `.neuroscope/sessions` in your home folder, one JSON file for each. Set `NEUROSCOPE_HOME` to use another place. A session holds settings, seed, tables and tests, not spikes. Its settings are enough to repeat a simulated session exactly. The public demo saves nothing.

## Architecture

```
neuroscope/learning/
  stimuli.py      patterns of pulses, checked against the limits of the CL1
  protocol.py     phases and trials of one culture, saved as JSON
  culture.py      a simulated culture whose ways of changing can be switched off
  responses.py    what followed every stimulus
  metrics.py      every measure with its written definition
  decoding.py     can a classifier tell the stimuli apart?
  statistics.py   comparisons with the culture as the unit
  experiments/    five experiments with a fixed protocol
  behavior/       closed-loop tasks
  engine.py       settings in, session out
  sessions.py     saved sessions and comparisons
  files.py        export as zip
  program.py      a protocol as a program for the CL API
  recorded.py     fits a recording to its protocol
neuroscope/core/quantum.py              physics of the quantum games
neuroscope/integrations/cortical_labs/
  learning_source.py, learning_run.py   the lab inside the simulator of cl-sdk
neuroscope/visualization/learning.py    charts
neuroscope/ui/learning/, ui/pages/lab_*.py   pages
```

Signals, spectra, quality, correlation, bursts and the synchronization index come from the modules that NeuroScope already had.

**Add an experiment.** Write a module in `experiments/` with a settings class and the functions `protocols`, `measure` and `conclude`, and add it to `OPEN_LOOP` and `engine.EXPERIMENTS`. The form, the background run, the history, the export and the CL program then work without further code. A page needs one function that draws the special charts.

## Documents

- [neural_learning_fundamentals.md](neural_learning_fundamentals.md): how neurons work and change
- [six_experiments_explained.md](six_experiments_explained.md): ten questions about each experiment
- [experiment_protocols.md](experiment_protocols.md): the exact protocols
- [neural_plasticity_and_memory.md](neural_plasticity_and_memory.md): what plasticity and memory mean
- [closed_loop_learning.md](closed_loop_learning.md): activity, feedback and games
- [quantum_games.md](quantum_games.md): the double slit and the qubit, from zero
- [dishbrain_and_biological_computing.md](dishbrain_and_biological_computing.md): published work with living cultures
- [simulator_vs_real_neurons.md](simulator_vs_real_neurons.md): what a simulation can and cannot show
- [scientific_references.md](scientific_references.md): sources

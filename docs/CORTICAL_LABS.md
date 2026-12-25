# Cortical Labs CL1

NeuroScope uses the public [CL SDK](https://github.com/Cortical-Labs/cl-sdk) (package `cl-sdk`, imported as `cl`). It uses only these documented calls: `cl.open`, `cl.is_simulator`, `neurons.get_channel_count`, `neurons.get_frames_per_second` and `neurons.loop` with the spikes and frames of each tick. The [API documentation](https://github.com/Cortical-Labs/cl-api-doc) describes them.

**NeuroScope never stimulates a CL1.** Acquisition and analysis send no pulse at all, and a test checks that. The one place that calls `stim()` is the **Experiment Builder**, which runs closed-loop plans on simulators: it checks `cl.is_simulator()` before every pulse and stops when it finds a physical CL1. See [the closed-loop section](#closed-loop-experiments) below.

## Without a CL1

The SDK runs its simulator, and NeuroScope marks the data as **SIMULATED**. It is random or replayed, and is no measurement of living neurons. Set the seed or a file to replay in `.env`. See `.env.example`.

Check the SDK for 5 seconds:

```bash
python -m neuroscope.integrations.cortical_labs.check_sdk
```

## On a CL1

**This has not been tested on a physical CL1.** According to the SDK documentation, the program must run on the CL1 itself, which has its own version of the package:

```bash
pip install -r requirements.txt
pip install /opt/cl-api-whl/cl_api-*.whl
```

Run the check above first. It must say `Origin: RECORDED`. If it says `SIMULATED`, Python still uses the simulator.

## Closed-loop experiments

The Experiment Builder designs rules of the form *when these channels fire,
stimulate those*, and runs them on a simulator. Through cl-sdk it uses
`cl.open`, `neurons.loop`, `cl.ChannelSet`, `cl.StimDesign`, `neurons.stim`
and `cl.sim.set_simulator_data_source`, all of them documented.

The simulator's own data is random and does not react to pulses, so a closed
loop would have nothing to change there. NeuroScope registers its own data
source (`response_model.py`), a made-up network that answers stimulation. It
is not a model of real tissue.

The limits NeuroScope enforces come from the SDK: up to 9 uA, at most 3 nC per
phase, pulse widths in steps of 20 us, and no pulse on the ground channels
0, 7, 56, 63 or the reference channel 4. A test checks them against
`cl.StimDesign`.

Every plan can be downloaded as a small program that uses only the CL API.
That program also refuses to run on a physical CL1, so that nobody stimulates
living neurons by accident. Before removing that check, have the plan reviewed
by whoever is responsible for the culture.

## Teaching a game

**Teach the Neurons** follows the loop of [DishBrain](https://pmc.ncbi.nlm.nih.gov/articles/PMC9747182) and of the public [embodied-neurocomputation](https://github.com/Cortical-Labs/embodied-neurocomputation) repository: pulses on some electrodes say what happens in the game, spikes on others choose the move, and the feedback is orderly after a success and random after a failure. The game is not Pong but the double-slit experiment. The page runs on NeuroScope's own simulated network (`core/teaching.py`), whose way of learning is written into it. None of the code of Cortical Labs is copied, because it is CC BY-NC 4.0.

`python -m neuroscope lesson` repeats the lesson that comes with the app.

The page also offers the game as a program for the CL API (`quantum_program.py`). In the cl-sdk simulator it shows that the program runs, but it cannot show learning, because the simulated spikes do not react to pulses. It refuses to run on a physical CL1.

## The Neural Learning Lab

Five of the six experiments can be saved as programs for the CL API (`learning/program.py`). They also refuse to run on a physical CL1. **Cortical Labs** on each page can run them inside the simulator of cl-sdk with NeuroScope's own culture as its source of spikes (`learning_source.py`, `learning_run.py`), and analyse `.h5` files that such a program recorded. The recording is matched to the protocol by its pulses, and files that do not fit are refused. See [simulator_vs_real_neurons.md](neural_learning_lab/simulator_vs_real_neurons.md).

## Recordings

NeuroScope opens the `.h5` files that `neurons.record()` writes: spikes, waveforms, stimulation times and raw signal. Use the path instead of an upload for large files, and choose which seconds of signal to read.

- Values are converted to microvolts with the factor 0.195 from the SDK.
- Channels 0, 7, 56 and 63 (ground) and 4 (reference) are left out of quality and connectivity.
- Stimulation times appear under **Spike Analysis, Response to events**.
- The layout follows version 1.0.1 of the SDK.

## Licence

`cl-sdk` is licensed CC BY-NC 4.0, which excludes commercial use. NeuroScope contains none of its code. The API documentation has no stated licence, so this repository links to it and does not copy it.

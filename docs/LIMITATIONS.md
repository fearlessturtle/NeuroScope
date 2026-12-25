# Limitations and roadmap

The limits of each method are in [METHODS.md](METHODS.md). This page is about the software.

## Not tested

- A physical CL1. Only the simulator of cl-sdk 1.0.1 was used.
- A running Open Ephys GUI or an acquisition board. The live client was tested with a program that sends the same messages.
- An Explore device. Explorepy 4.5.1 was tested while it replayed a file.
- Recordings of living neurons on an array. The analysis was checked with synthetic data that has known answers, and with public scalp EEG in the case study.
- The hosted online demo. Demo mode was run locally, but it has never been deployed.

## The closed-loop experiment builder

- The simulated network is NeuroScope's own invention. Its rates, delays and spread were chosen to be plausible, and **fitted to no measurement**. Results describe the rule and the model, not living neurons.
- Nothing in the model is learned or lasting, so the recovery phase always returns to the baseline. Real cultures may not.
- Experiments stimulate simulators only. The check is `cl.is_simulator()` before every pulse, which has only been tried where that call returns true.
- Repeats with other random activity show how much a result varies by chance. They are not a statistical test.
- The cl-sdk simulator runs in accelerated time, so the latencies it reports are not the latencies of a CL1.

## The Neural Learning Lab

- Its cultures and networks are simulated, and their ways of changing are written into them with invented numbers. A result shows that a protocol and its analysis work, and nothing about living neurons.
- Real cultures drift, differ from each other and often change less. They need more units than the simulator suggests.
- Protocols were recorded and analysed in the simulator of cl-sdk 1.0.1, **never on a CL1**.
- Closed-loop tasks run only on NeuroScope's own network. The double slit also exists as a program for the CL API.
- A stronger response is not a stronger synapse. LTP, LTD and consolidation cannot be shown with electrodes alone.
- The quantum games use textbook formulas for the electrons and an ideal qubit without errors.

## The case study

- One minute per condition and 30 people of 109, which showed the large alpha effect but may miss smaller ones.
- Eyes open always came first in the dataset, so the order cannot be separated from the condition.
- Changes outside the alpha band were not planned and have no test.

## Limits

- By default, the analysis uses up to 60 s of signal, and less when the recording has many channels at a high rate (about 20 s for 64 channels at 25 kHz). Each page says so. Spike times are used in full.
- Signals are held in memory. 64 channels at 25 kHz take about 6 MB per second.
- Only the last 30 s of signal are kept during live recording. All spikes are kept.
- The 2D electrode map is made for 8 x 8 arrays. Other layouts are placed on a square grid in the 3D view.
- Lost samples in Open Ephys files are reported, but later times are not corrected.
- There is no spike sorting.
- The app has no login. It is meant for one person on one computer.

## Ideas for later

1. Test on a CL1 and with an Open Ephys board.
2. Read NWB files.
3. Spike sorting through SpikeInterface.
4. Multitaper spectra, and separation of rhythms from the background.
5. Statistics over groups of recordings, with the recording as the unit.
6. Raw signal of long recordings from disk instead of memory.

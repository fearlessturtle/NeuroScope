# Simulator and real neurons

> A result from the simulator can never show that living neurons learn. It shows what follows from the rules that somebody wrote.

## What NeuroScope simulates

**The learning culture** (experiments 1, 2, 3, 5 and 6) has 64 electrodes. It fires by chance, takes part in random network bursts, and answers pulses with spikes nearby, a few milliseconds later. It can change in three ways, each written into it:

| Way | Rule | Used in |
|---|---|---|
| Pairing | A pulse at A up to 100 ms before one at B lets A drive what B drives | Patterns, association, memory |
| Tiring | Each pulse weakens its path by 8%, which recovers with a time constant of 30 s | Habituation |
| Coupling | Each pulse makes electrodes more likely to join network bursts | Synchronization |

Half of what pairing and coupling add is kept, and half is forgotten with a time constant of five minutes.

**The learning network** (experiment 4 and the games) connects eight sensory electrodes to the motor groups. After feedback, connections that were just active become stronger or weaker.

**All numbers are invented.** They were chosen so that the standard experiments show a change with ten cultures. They were fitted to no recording.

## What is different in real cultures

| | Simulator | Living culture |
|---|---|---|
| Ways of changing | Three, known | Many, partly unknown, at the same time |
| Without treatment | Stays the same | Drifts over minutes, hours and days |
| Bursts | Random, all of one kind | Structured, change with age and stimulation |
| Pulses | Leave a clean response | Leave an electrical artifact, and can harm cells and electrodes |
| Two cultures with the same settings | Exact twins | Do not exist |
| Age, temperature, medium | Do not matter | Matter a lot |
| Effects | As large as the settings make them | Often small, and sometimes absent |

Two consequences for planning:

1. **Living cultures need more units than the simulator suggests.** Simulated treated and control cultures are twins and are compared in pairs. Real ones are different cultures and are compared as independent groups, which needs more of them.
2. **The effects of the simulator are no forecast.** Use a pilot study to estimate how much real cultures vary.

## The three levels

| | What happens | What it can show |
|---|---|---|
| 1. NeuroScope's model | Everything runs inside the app | The design and the analysis work |
| 2. The simulator of cl-sdk with that model | The protocol runs as a program through the CL API, and its .h5 file is analysed | The program, the timing and the file work too |
| 3. A CL1 with living cells | Not done by NeuroScope | Something about cells |

Level 2 is under **Cortical Labs** on each experiment page. The simulator of cl-sdk alone makes random spikes that ignore pulses, so NeuroScope puts its own culture into it. Its time runs faster than real time, so its delays are not those of a device.

## Going to a device

NeuroScope never sends a pulse to a device, and its programs stop when they find one. If a laboratory wants to use such a program, these steps belong to **the people responsible for the culture**:

1. Read the current official documentation of Cortical Labs [20], above all the limits for stimulation.
2. Review the protocol: electrodes, current, width, number and spacing of pulses. NeuroScope checks its protocols against the limits that it knows from cl-sdk 1.0.1: at most 9 uA and 3 nC per phase, pulse widths in steps of 20 us, and no pulses on electrodes 0, 4, 7, 56 and 63. Limits of a device may differ, and staying below them does not make a protocol harmless.
3. Test the program in the simulator.
4. Get the approval that your institution requires.
5. Only then remove the check, on your own responsibility, and stay with the culture.

Afterwards, open the .h5 files under **Cortical Labs**, step 3. The recording counts as *recorded* only if the file says that it comes from a device.

## Words to use

| Say | Do not say |
|---|---|
| "The simulated response to A rose" | "The neurons learned A" |
| "The analysis finds the change that was built in" | "The experiment proves associative learning" |
| "Contingent feedback raised the score of the model" | "The culture enjoys the reward" |

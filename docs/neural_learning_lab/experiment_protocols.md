# Protocols

These are the standard settings. Every number can be changed on the page of the experiment and is saved with the session. All stimuli keep to the limits that NeuroScope knows from cl-sdk 1.0.1, which says nothing about whether a protocol is good for a culture.

> Do not send these protocols to living cells without the steps in [simulator_vs_real_neurons.md](simulator_vs_real_neurons.md).

## For all experiments

| | |
|---|---|
| Unit of observation | One culture. Trials and electrodes of one culture are averaged first |
| Groups | Treated and control, ten cultures each |
| Pairing | Simulated: both groups start with identical twins and are compared in pairs. Recorded: independent groups |
| Response window | From 3 ms after a pulse to 60 ms after the last pulse of the stimulus |
| Evoked spikes | Spikes in the window, minus what the second before the stimulus predicts |
| Test | Permutation test: signs flipped for pairs, groups shuffled for independent cultures |
| Interval | 95%, from the t distribution (Welch for independent groups) |
| Several tests | The main comparison stands alone. All others are corrected by Holm's method |
| Effect size | Mean difference over its SD, corrected for few cultures |
| Order of stimuli | Random by the seed, the same in both groups |

**Before a study with real cultures**, also write down: how many cultures and why, which ones are left out and by which rule, their age and preparation, and who analyses without knowing the groups. Take cultures of the same preparation into both groups, and assign them at random.

---

## 1. Pattern Recognition

| | |
|---|---|
| Research question | Can neuronal networks develop distinguishable activity patterns in response to different inputs? |
| Hypothesis | After training, a classifier tells the responses apart more often than before, and more than in untrained cultures |
| Independent variables | Training or rest, pattern, test number |
| Dependent variables | Classification accuracy (main), similarity of responses, variability |
| Control | The same tests at the same times, with rest in place of the training |
| Baseline | Test 0: 20 trials of each of 3 patterns, 3 s apart, 0.2 uA |

**Procedure.** (1) Test 0. (2) Two rounds of: 50 training trials of each pattern at 2.0 uA, every 2 s in mixed order; 60 s pause; the same test again.

**Data collection.** Spike times of all electrodes, and the time and name of every stimulus.

**Analysis.** Spikes of each electrode in four parts of the window go into a nearest-mean classifier with cross-validation. Main comparison: change of the accuracy from the first to the last test, trained against control.

**Interpretation.** A larger rise than in the control is consistent with responses that training made more distinct. Accuracy above 33% alone is not.

**Confounds.** Stronger responses in general. Drift during a test, which the mixed order spreads over the patterns. Pulse artifacts that differ between patterns, for which 3 ms are left out.

---

## 2. Associative Learning

| | |
|---|---|
| Research question | Does repeated pairing of stimuli produce measurable changes in neuronal responses? |
| Hypothesis | After pairing, A alone evokes more spikes in the electrodes of B, and more than after unpaired stimuli |
| Independent variables | Time between A and B, before or after |
| Dependent variables | Spikes after A in the electrodes of B (main), similarity, response to B, latency |
| Control | As many stimuli A and B, 2.5 s apart |
| Baseline | 12 tests of each stimulus, 8 s apart |

**Procedure.** (1) Baseline. (2) 60 pairs, one every 5 s, with B 30 ms after A. (3) 90 s pause. (4) 12 tests of each.

**Data collection.** As above. The early spikes after each A during the pairing are kept too.

**Analysis.** The 12 electrodes of B are those that answer B most and A least **in the baseline**. They are fixed before the result is seen. Main comparison: change of the spikes after A in them, paired against unpaired.

**Interpretation.** A difference is consistent with a link made by closeness in time.

**Confounds.** Network bursts that join both sites. A stronger culture in general, for which the response to B is compared too. Tiredness that differs between groups.

**Next controls.** B before A. A alone and B alone. Other delays.

---

## 3. Habituation

| | |
|---|---|
| Research question | Do neuronal responses decrease during repeated stimulation, and can they recover after stimulation stops? |
| Hypothesis | A falls below its baseline, B falls less, and rest brings A back |
| Independent variables | Repetition or rest, stimulus, time after the series |
| Dependent variables | Evoked spikes in percent of the baseline (main), latency, answering electrodes |
| Control | The same tests at the same times, without the series |
| Baseline | 10 trials each of A and B, one stimulus every 10 s |

**Procedure.** (1) Baseline. (2) A 60 times, every 2 s. (3) 4 tests each of A and B. (4) 120 s rest. (5) Recovery test like the baseline.

**Data collection.** As above.

**Analysis.** Each response is divided by the culture's own baseline. Main comparison: A after the series, repeated against control. Then A against B, after the rest against before it, and after the rest against baseline.

**Interpretation.** A fall that is special to A and recovers is consistent with depression of its path.

**Confounds.** Damage or a changed electrode (no recovery). Spontaneous bursts shortly before a test. Tests that tire by themselves, so they are few.

**Next controls.** Repeat at another rate: faster repetition should lower the response more. Give a strong other stimulus and see whether A returns, which is called *dishabituation*.

---

## 4. Reward-Based Learning

| | |
|---|---|
| Research question | Can feedback influence neuronal activity and improve performance in a closed-loop task? |
| Hypothesis | Networks whose feedback depends on their own success improve more than networks with as much random feedback |
| Independent variables | Kind of feedback (five groups), session, time in the session |
| Dependent variables | Score (main), repetition of moves, firing rate, lead of the winning group, and measures of the task |
| Controls | Random feedback, no feedback, and only one of the two kinds |
| Baseline | The first fifth of the first session |

**Procedure.** Three sessions of 10 minutes of the chosen task. Between sessions, 60% of what changed is kept.

**Data collection.** Every trial with its move, outcome and feedback, and the score in fifths of each session.

**Analysis.** Improvement is the last fifth of the last session minus the first fifth of the first one. Main comparison: contingent against random feedback. The verdict "changed" also needs an interval above zero against no feedback.

**Interpretation.** An advantage shows that the link between move and feedback matters **in this simulated network**.

**Confounds.** The first fifth already contains some learning, so the improvement is a low estimate. A network that prefers one move by chance. Stimulation that moves activity by itself. Tasks that are too easy.

---

## 5. Neural Synchronization

| | |
|---|---|
| Research question | Does stimulation change coordination between different regions of the neuronal network? |
| Hypothesis | Spontaneous activity is more correlated after stimulation, and more than in cultures without it |
| Independent variables | Stimulation or rest, before or after |
| Dependent variables | Synchronization index (main), correlation between regions, network bursts, firing rate, spectrum |
| Control | The same recording times without pulses |
| Baseline | 180 s without pulses |

**Procedure.** (1) 180 s recording. (2) 30 pulses at each of four sites, one per second, in mixed order. (3) 10 s pause. (4) 180 s recording.

**Data collection.** Spike times of all electrodes. No pulses during the two recordings.

**Analysis.** Spikes in bins of 100 ms, correlation of all pairs of active electrodes, and their mean. Main comparison: change of the index, stimulated against control.

**Interpretation.** A larger change is consistent with stronger coordination, if the firing rate does not explain it.

**Confounds.** Firing rate. Few bursts in a short recording. Electrodes that are silent in one of the recordings. The size of the bins.

---

## 6. Memory & Retention

| | |
|---|---|
| Research question | Do neuronal response changes persist after stimulation ends? |
| Hypothesis | Training makes the response to a test pulse stronger, and part of it is still there after a rest, beyond the control |
| Independent variables | Training or rest, time of the test |
| Dependent variables | Evoked spikes after the rest (main), immediate change, retention, latency, similarity |
| Control | The same tests at the same times, with rest in place of the training |
| Baseline | 15 test pulses, 6 s apart |

**Procedure.** (1) Baseline. (2) 40 trains, one every 3 s. (3) 90 s pause. (4) 15 test pulses. (5) 600 s rest. (6) 15 test pulses.

**Data collection.** As above.

**Analysis.** Main comparison: change from the baseline to the delayed test, trained against control. Retention is the delayed change beyond the control divided by the immediate one, with a bootstrap interval over cultures. It is not given when the immediate change may be zero.

**Interpretation.** A delayed difference is consistent with a change that lasts at least that long.

**Confounds.** Drift. Training by the tests themselves. Tiredness at the immediate test. Changes of temperature or medium during a long recording.

---

## Record it on another system

1. On the page of the experiment, open **Cortical Labs** and download the program of a group. It is an ordinary Python file for the CL API that stops when it finds a device.
2. Run it in the simulator. It writes an .h5 file.
3. Open the files in step 3. NeuroScope finds the shift between the pulses in the file and the protocol, and refuses files that do not fit.

# The six experiments explained

Each experiment answers the same ten questions. The exact timing is in [experiment_protocols.md](experiment_protocols.md). The example numbers come from the standard settings with ten simulated cultures in each group and seed 1. You get the same ones when you press Run.

> All example results are simulated. They show what the program does with rules that were written into it, not what living neurons do.

---

## Experiment 1: Pattern Recognition

**1. What is it?** Three patterns of pulses, A, B and C, are given many times in mixed order. A classifier then tries to name the pattern from the spikes alone.

**2. What do we investigate?** Whether training makes the responses to different inputs easier to tell apart.

**3. What happens to the neurons?** A pulse makes cells near its electrode fire. These excite others. Each pattern uses other electrodes, so it leaves another trace. If the electrodes of one pattern are active together again and again, the links between them may grow stronger, and the trace becomes clearer.

**4. Scientific principle.** Hebbian strengthening, and *population coding*: information lies in which cells fire, not in one cell.

**5. How the stimulation works.** Each pattern is three electrodes in one corner, pulsed 20 ms apart. Tests are weak (0.2 uA) so that there is room to improve. The training uses the same patterns, only stronger (2.0 uA).

**6. What NeuroScope measures.** Classification accuracy, how similar the mean responses are, which patterns are mixed up, and the spikes on each electrode. The classifier is tested only on trials that it has not seen.

**7. Expected result.** Accuracy rises from 62% to 78% in trained cultures, and to 68% in untrained ones. Guessing gives 33%.

**8. Interpretation.** The rise beyond the control was 10.5 points (95% interval 3.7 to 17.3).

**9. What counts as evidence?** Only the rise **beyond the untrained control**. Accuracy above chance is no evidence of learning at all: it was at 62% before any training, because the patterns reach different electrodes.

**10. Limitations.** The classifier recognizes, not the culture. A rise may also come from stronger responses in general. Whether the network *uses* the difference needs a closed loop.

**Practical example.** Imagine three doorbells that sound alike through a thick wall. After hearing each many times you may tell them apart. Here the "wall" is the weak test pulse, and the training may make the echo of each bell more its own.

---

## Experiment 2: Associative Learning

**1. What is it?** Stimulus A is followed by stimulus B, 30 ms later, sixty times. Before and after, A and B are tested alone.

**2. What do we investigate?** Whether A alone comes to evoke activity where before only B did.

**3. What happens to the neurons?** Cells that A excites fire shortly before cells that B excites. In many synapses this order leads to strengthening. Later, A alone may reach the cells of B.

**4. Scientific principle.** Spike-timing-dependent plasticity in the cells, and classical conditioning as the example from behaviour.

**5. How the stimulation works.** A and B are three electrodes each, far apart. The control gets just as many of both, but always 2.5 seconds apart.

**6. What NeuroScope measures.** Spikes after A on the twelve electrodes that belong to B, how alike both responses are, latency, and the change during the pairings.

**7. Expected result.** A evokes 0.7 spikes in the electrodes of B before the pairing and 4.5 after it. After unpaired stimuli it is 0.9.

**8. Interpretation.** In the simulation, being close in time caused the change, since everything else was equal.

**9. What counts as evidence?** The difference to the **unpaired** control. A higher response or correlation in the paired group alone may come from the stimulation itself.

**10. Limitations.** A full proof also needs the reversed order (B before A), other delays, and a test of how long the change lasts. In real cultures a network burst can carry A to B without any new link.

**Practical example.** You smell coffee, and a moment later hear the cup on the table. After weeks, the smell alone makes you listen for the cup. If smell and sound came equally often but at unrelated times, it would not.

---

## Experiment 3: Habituation

**1. What is it?** The same stimulus A is repeated sixty times, every two seconds. Then follow a test, a rest and another test. Stimulus B is only tested.

**2. What do we investigate?** Whether the response falls with repetition, whether this is special to the repeated stimulus, and whether rest brings it back.

**3. What happens to the neurons?** Synapses that fire often use up the transmitter that is ready for release. Cells also adapt. The response shrinks. During rest the stock fills again.

**4. Scientific principle.** Short-term synaptic depression in the cells, and habituation in behaviour.

**5. How the stimulation works.** Baseline tests come every ten seconds, so that they tire nothing. The series comes every two seconds.

**6. What NeuroScope measures.** Evoked spikes in percent of the culture's own baseline, for A and B, after the series and after the rest.

**7. Expected result.** A falls to 48% of its baseline, B stays at 115%, and after two minutes A is back at 96%.

**8. Interpretation.** A fell and B did not, so the culture did not simply become weaker. A came back, so nothing was broken.

**9. What counts as evidence?** Three things together: a fall beyond the control, **B less affected than A**, and **recovery**.

**10. Limitations.** Emptied synapses, adapted cells and true habituation look the same here. Habituation is a word for behaviour. In a culture, *response depression* or *adaptation* is safer.

**Practical example.** You stop noticing the fan in your room. When somebody calls your name, you hear it at once (that is B). After a quiet hour the fan is noticeable again (that is the recovery).

---

## Experiment 4: Reward-Based Learning

**1. What is it?** The network plays a task. Its activity decides on moves, and it feels orderly pulses after a success and noise after a failure. The standard task is the **double slit** from quantum physics: are there stripes on the screen?

**2. What do we investigate?** Whether feedback about its own success improves the score.

**3. What happens to the neurons?** In the simulation, connections that were just active become stronger after orderly pulses and weaker after noise. Whether anything like this happens in living cultures is an open question.

**4. Scientific principle.** Closed-loop control, and learning from consequences (reinforcement).

**5. How the stimulation works.** Eight sensory electrodes show the state of the task. The spikes of two or three motor groups are counted, and the busiest group is the move. See [closed_loop_learning.md](closed_loop_learning.md).

**6. What NeuroScope measures.** The score in each part of each session, spikes, how clearly the winning group leads, and whether a move is repeated after a good signal. Navigation adds targets, collisions and the efficiency of the way. The qubit lock adds opened locks.

**7. Expected result.** Right answers rise from 66% in the first fifth of the first session to 76% at the end. With random feedback they end at 46%. The best possible is 88%.

**8. Interpretation.** The improvement was 15.5 points larger than with random feedback (9.5 to 21.6). The group with random feedback had as many pulses, so the *link to the own move* matters. Seed 1 is a lucky one: over the seeds 1 to 12 the difference was between 5 and 16 points, 11 on average, and in one of the twelve the result was "no change shown". This is what an effect looks like that is real but not large, and why one run is never the last word.

**9. What counts as evidence?** Doing better than **random feedback and no feedback**. A rising score alone is not enough.

**10. Limitations.** The rule of change is a known algorithm, so the success is algorithmic. "Reward" is a short word for a kind of pulse here. Nothing shows that a culture wants it. And the network sorts pulses. It knows nothing about electrons.

**Practical example.** You learn a game whose rules nobody explains. After each move a pleasant chime or an ugly buzz follows. You get better. If chime and buzz came at random, you would not, although you hear as many.

---

## Experiment 5: Neural Synchronization

**1. What is it?** Three minutes of spontaneous activity are recorded before and after stimulation at four places of the array.

**2. What do we investigate?** Whether the regions fire together more than before.

**3. What happens to the neurons?** Cells that are often active in the same period may connect more strongly. Then more of them join each network burst.

**4. Scientific principle.** Functional connectivity and network bursts.

**5. How the stimulation works.** One pulse every second, at one of four sites in mixed order, 30 at each site. The recordings before and after contain no pulses.

**6. What NeuroScope measures.** The synchronization index (mean correlation of all pairs of electrodes), correlation within and between regions, network bursts, firing rate, the spectrum of the population, and the network as a graph.

**7. Expected result.** The index rises from 0.036 to 0.123. In cultures without stimulation it stays at 0.035.

**8. Interpretation.** In the simulation the stimulation increased how many electrodes take part in a burst.

**9. What counts as evidence?** A change beyond the control that is **not explained by the firing rate**. The page always shows both.

**10. Limitations.** Correlation is no connection. Two electrodes also fire together when a third drives both. More synchrony is not better: very high synchrony is typical of seizures. And it is no sign of learning by itself.

**Practical example.** Spectators in a stadium clap at random. After some practice with a drum they clap in waves, even when the drum is gone. But they may also just clap more, and then you hear more claps at the same time by chance.

---

## Experiment 6: Memory & Retention

**1. What is it?** A test pulse, a training with forty fast trains, a test, ten minutes of rest, and a last test.

**2. What do we investigate?** Whether the change is still there when the stimulation is long over.

**3. What happens to the neurons?** The path may be strengthened. Part of it fades within minutes, and part stays.

**4. Scientific principle.** Short-term and long-term plasticity, and retention.

**5. How the stimulation works.** Four electrodes along a diagonal of the array. The test pulses them at the same time, and a train one after the other, 10 ms apart. A pause of 90 seconds before the first test lets tired paths recover.

**6. What NeuroScope measures.** Evoked spikes, latency, which electrodes answer, similarity to the baseline, and **retention**: the change after the rest as a share of the change right after training, both beyond the control.

**7. Expected result.** 9.3 spikes before training, 13.0 after it, and 12.5 after the rest. Retention is 83%.

**8. Interpretation.** Most of the simulated change outlasted ten minutes. The rest was forgotten, as written into the culture.

**9. What counts as evidence?** The **delayed** difference to a control that rested equally long.

**10. Limitations.** Minutes are not long-term memory. That would need tests over hours and days, a change that is special to what was trained, and evidence from synapses.

**Practical example.** You learn a phone number. A minute later you know it. The real question is whether you know it in ten minutes, and whether you know it better than a person who never heard it but guesses.

---

## Try to fool the lab

The best way to understand the controls is to break things:

1. Remove **pairing**, **tiring** and **coupling** from the simulated culture and run any of the five open-loop experiments. The answer should be "no change shown", except by chance in up to about 1 of 20 runs.
2. Use only five cultures. Effects that were clear become "unclear", because this test cannot go below p = 0.06 with five pairs. It takes at least six.
3. Set **How much one feedback can change** to zero in Experiment 4.
4. Set the pause of Experiment 6 to zero. The training now hides its own gain at the first test.

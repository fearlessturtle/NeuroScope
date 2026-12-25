# How neurons work, and how they change

This document starts from zero. Numbers in brackets lead to [scientific_references.md](scientific_references.md).

## How neurons communicate

A neuron collects signals on its branches (**dendrites**), adds them up in the **cell body**, and sends a signal along one long arm (the **axon**) to many other neurons. Inside a cell the signal is electrical. Between cells it is mostly chemical.

## Action potentials

At rest, the inside of a neuron is about 70 thousandths of a volt more negative than the outside. When enough input arrives, channels in the membrane open, sodium rushes in, and the voltage jumps up and falls back within one or two milliseconds. This pulse is the **action potential**, or **spike**.

A spike is all or nothing. A stronger input does not make a bigger spike. It makes more of them. After each one the cell needs a short break, the **refractory period**.

An electrode next to the cell sees a small echo of the spike, typically tens of microvolts. That is what NeuroScope detects. One electrode may hear several cells.

## Synaptic transmission

At the end of the axon is a **synapse**. A spike opens calcium channels there, and calcium makes small packets of **neurotransmitter** open into the gap. The transmitter binds to receptors of the next cell and moves its voltage up (**excitation**, often glutamate) or down (**inhibition**, often GABA).

The **strength** of a synapse is how much the next cell reacts to one spike. It depends on how much transmitter is released and on how many receptors wait for it. Both can change.

## Networks

Cultured neurons grow connections by themselves. After days to weeks, a culture fires in **network bursts**: many cells within a fraction of a second, then a pause. These bursts disturb almost every measurement of learning, because they come and go on their own.

## Neural plasticity

**Plasticity** is any lasting change in how neurons respond or connect. It is the leading explanation of how brains learn. But plasticity is not the same as learning. A network can also change because it was damaged, because it got older, or for no useful reason.

### Long-term potentiation (LTP)

In 1973, Bliss and Lømo stimulated a pathway in the hippocampus of anaesthetized rabbits with short, fast trains. Afterwards the same test pulse evoked a larger response, for 30 minutes to 10 hours [1]. This is **LTP**: a lasting strengthening of synapses after strong or well-timed activity.

### Long-term depression (LTD)

Slow, long stimulation can do the opposite and weaken synapses for a long time [2]. A network that could only strengthen would soon be at its limit, so weakening matters as much.

### Timing

In cultured hippocampal neurons, the order of spikes within a few tens of milliseconds decided the direction [3]. Input just before the output strengthened a synapse, and input just after it weakened it. This is called **spike-timing-dependent plasticity**.

## Habituation

**Habituation** is a weaker reaction to a stimulus that comes again and again. You stop hearing a clock. It is not fatigue: a different stimulus still works, and after a rest the reaction comes back. A review from 2009 lists ten characteristics that belong to it [4]. It is defined for behaviour. In a culture the same picture can come from emptied synapses, so *response depression* or *adaptation* is the more careful word.

## Associative learning

In **associative learning**, two events that occur together become linked. The best known case is the dog that expects food when a bell rings. The proof always needs a control in which both events occur equally often but **not** together. Otherwise stimulation itself, and not the pairing, may be the cause.

## Neural adaptation

**Adaptation** means that a cell lowers its response during steady input, within milliseconds to seconds. It needs no change of synapses and usually disappears soon. It is easily mistaken for learning when a test follows too quickly.

## Memory and retention

A change becomes a **memory** only if it is still there later and depends on what happened. **Retention** is how much of it remains after a delay. In the brain, new memories are first fragile and are then stabilized over hours to years, which is called **consolidation**. More in [neural_plasticity_and_memory.md](neural_plasticity_and_memory.md).

## What this means for a culture

| Observation | Could be learning | Could also be |
|---|---|---|
| Stronger response after training | Strengthened synapses | More spontaneous activity, a burst, drift |
| Weaker response after repetition | Habituation, LTD | Emptied synapses, damaged cells, a worse electrode |
| More synchrony | New or stronger links | A higher firing rate, a shared input |
| Better score in a game | Adapted behaviour | Luck, or stimulation that moves the activity by itself |

The six experiments are built to separate the middle column from the right one.

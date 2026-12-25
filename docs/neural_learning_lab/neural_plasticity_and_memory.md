# Plasticity and memory

Numbers in brackets lead to [scientific_references.md](scientific_references.md).

## Hebb's idea

In 1949 Donald Hebb proposed that when one cell repeatedly helps to fire another, the connection between them becomes stronger. The short version, "cells that fire together wire together", leaves out an important part: the first cell must **help to cause** the firing, so it has to be active slightly earlier. Experiments on spike timing later showed that the order matters [3].

## Synaptic strengthening and weakening

| | Strengthening | Weakening |
|---|---|---|
| Lasting form | LTP [1] | LTD [2] |
| Typical cause | Strong, fast or well-timed activity | Long, slow activity, or the wrong order |
| A common mechanism, in short | Much calcium enters the receiving cell, and receptors are added | A little calcium enters for a long time, and receptors are removed |
| Without the other one | Everything ends at the maximum | Everything ends at zero |

## Short-term and long-term

**Short-term plasticity** lasts milliseconds to minutes. A synapse releases more because calcium is left over (**facilitation**), or less because its packets are used up (**depression**) [5]. It passes by itself.

**Long-term plasticity** lasts an hour or much longer. It has an early phase that changes existing proteins and a late phase that needs new ones.

This is why the test in Experiment 6 waits before it looks. A change that is seen only seconds after the training may be short-term.

## Memory consolidation

New long-term changes are fragile at first. **Synaptic consolidation** takes hours and needs new proteins. **Systems consolidation** takes days to years and moves memories between brain regions, partly during sleep [6]. A culture has no such regions. Only the first kind could be studied in it.

## Experiments on retention

A retention experiment has at least four parts:

1. **Baseline**: a weak test pulse, a few times.
2. **Training**, or the same time without it for the control.
3. **Immediate test**: the same weak pulse.
4. **Delayed test**: the same pulse after a rest.

Traps:

- **Tests are stimuli too.** Many strong tests train the culture. Use few and weak ones, and give the control the same.
- **Drift.** Cultures change by themselves over an hour. Only a control that ran equally long shows how much.
- **Tired synapses** hide a gain right after the training. The protocol therefore has a pause before the immediate test.
- **A share of nothing.** If there was no clear immediate change, a retention in percent has no meaning. NeuroScope then gives none.

What published work found in cultures is mixed. Some groups changed responses for many minutes [8, 9, 10]. Others, with several kinds of electrical stimulation, found hardly any difference to the natural drift [7]. In another study a memory of single inputs lasted about one second [11]. This is a good reason to plan the control first.

## What NeuroScope can measure, and what it cannot

| Question | NeuroScope, from electrodes | What else it would take |
|---|---|---|
| Did the response to a pulse change? | Yes: spikes, latency, electrodes that answer | |
| Is the change larger than in a control? | Yes, with enough cultures | |
| Does it last? | Yes, for as long as you record | |
| Did firing or synchrony change? | Yes | |
| Did a **synapse** become stronger? | No. A response passes many cells and synapses | Patch-clamp recording of connected pairs |
| Is it LTP? | No. It could be *consistent with* LTP | Blocking NMDA receptors, which should prevent the usual form |
| Before or after the synapse? | No | Paired pulses, miniature currents, imaging of receptors |
| Were new proteins needed? | No | Inhibitors of protein synthesis |
| Did the wiring change? | No | Microscopy of spines and axons over time |
| Are the cells healthy? | Only indirectly, by rate and noise | Staining, microscopy, impedance of the electrodes |

When you write up a result, say "the evoked response rose by 40% beyond the control, and 80% of that was left after ten minutes". Do not say "the culture formed a memory".

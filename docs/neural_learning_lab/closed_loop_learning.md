# Closed-loop learning

Numbers in brackets lead to [scientific_references.md](scientific_references.md).

## What closed loop means

In an **open loop**, stimuli follow a list that was written before. In a **closed loop**, the next stimulus depends on what the network just did. The network influences its own input, as an animal does when it moves.

```
      game  ---- sensory pulses ---->  network
        ^                                 |
        |                              spikes
     feedback pulses                      |
        |                                 v
     outcome  <---- move <---- busiest group of electrodes
```

## From activity to a move

The lab uses the simplest rule that works:

1. Eight **sensory** electrodes tell the network what happens. In the double slit, each one is a zone of the screen. In navigation, each one is a direction.
2. Other electrodes are read out in two or three **motor groups**, one for each move.
3. The spikes of each group are counted for half a second. The busiest group decides.

The groups are chosen by the experimenter. The network has no idea what "stripes" or "left" means.

## How feedback is delivered

After a good move, all electrodes get a short, orderly burst: **predictable**. After a bad one, they get pulses at random places and times: **unpredictable**. The idea behind it, proposed for living cultures, is that a network changes until its input becomes more predictable [12]. That idea is debated.

The lab compares five groups that start with identical networks and games:

| Group | After success | After failure |
|---|---|---|
| Contingent | Orderly | Noise |
| Predictable only | Orderly | Nothing |
| Unpredictable only | Nothing | Noise |
| Random feedback | As much of both as the contingent group, but at random | |
| No feedback | Nothing | Nothing |

**Random feedback** is the most important control. It gets the same amount of stimulation. Only the link to the network's own moves is missing. The main comparison of Experiment 4 is contingent against random.

## The virtual tasks

| Task | The network feels | It decides | Measured |
|---|---|---|---|
| Double slit | Where 12 electrons landed | Stripes or no stripes | Right answers, and the best score that is possible |
| Unlock the qubit | At which of 8 angles a qubit points | Turn left, measure, turn right | Good moves, share of opened locks |
| Navigation | Direction of the shortest way, and near or far | Left, forward, right | Good moves, targets, collisions, efficiency of the way |
| Pattern discrimination | Eight dots of a shape, some wrong | Cross, ring or bar | Right answers, and a classifier on the activity |
| Find the food | As navigation, without obstacles | Left, forward, right | Good moves |

[quantum_games.md](quantum_games.md) explains the first two from zero.

## How learning can be evaluated

A rising curve is not enough. Ask:

1. **Does it beat random feedback?** If not, stimulation or practice did it.
2. **Does it beat no feedback?** The lab says "changed" only if it does both.
3. **Is it still there in the next session?** The lab has several sessions with breaks. How much survives a break is a setting, not a finding.
4. **Did a move become more likely after an orderly signal?** In the group with random feedback, the lab compares how often a move is repeated after each kind of signal. Only there is the signal independent of the move.
5. **Could a trivial strategy score as well?** Know the score of guessing and the best possible one.
6. **How many cultures?** Thousands of trials in one culture are still one culture.

## Is this reinforcement learning?

Reinforcement learning in machine learning (ML) and learning by feedback in a culture look alike and are different things.

| | ML | A living culture | The simulated network of the lab |
|---|---|---|---|
| What learns | A program | Cells | A program |
| Reward | A number that an algorithm maximizes | Electrical pulses. Nobody knows whether they mean anything to the cells | A number, +1 or -1 |
| Rule of change | Known, written by people | Unknown, many processes at once | Known: a three-factor rule called REINFORCE [13] |
| Inside | Every weight can be read | Only spikes near electrodes | Every connection can be read |
| Repeatable | Exactly | No | Exactly |

So the network in the lab **is** a small machine-learning program that looks like a culture. That is why its success says nothing about cells. Do not call the pulses a biological reward unless an experiment has shown that they reinforce something.

# DishBrain and biological computing

Numbers in brackets lead to [scientific_references.md](scientific_references.md). NeuroScope is not connected to Cortical Labs.

## Why connect neurons to a computer

People have grown nerve cells on electrode arrays for decades. A culture on an array can be stimulated and recorded for weeks, which makes it a small, accessible model of a network. **Biological computing** goes a step further and asks whether such a network can do useful work.

## Earlier work

- **2001, Shahaf and Marom.** Cultures were stimulated until a chosen electrode answered in time, and then the stimulation stopped. Many cultures came to answer sooner [9].
- **2005, Ruaro and others** reported that cultures could be trained to answer differently to two spatial patterns [18].
- **2006, Wagenaar and others** tried several published kinds of stimulation in dense cultures and found hardly any lasting change beyond drift [7]. This negative result is one of the most useful papers in the field.
- **2008, Bakkum and others** chose the training stimulus by the effect it had. With the closed loop, 18 of 23 experiments moved the activity in the wanted direction, and with random training 4 of 23 [10].

## DishBrain, 2022

Kagan and others, led by Cortical Labs, connected cultures of mouse cells and of human cells grown from stem cells to a simple version of the video game *Pong* [12].

- Eight sensory electrodes said where the ball was, by place and by rate (4 to 40 Hz).
- The activity of two motor regions moved the paddle.
- After a **hit** came a short predictable burst (100 Hz for 100 ms on all electrodes). After a **miss** came four seconds of unpredictable pulses.
- Controls got no feedback, or no stimulation at all.

The authors reported longer rallies within the first five minutes in the groups with feedback, and not in the controls. They also reported that learning **between** sessions was not robust: cultures seemed to start again.

### What was debated

The paper used the word *sentience* in a narrow, technical sense. A group of researchers objected in a letter that the data did not support this and similar words [19]. That dispute is about words. The measurements stand apart from it, and need repetition by other groups, as all measurements do.

Points to keep in mind when you read the paper: the differences are statistical, over many sessions. The paddle can profit from any general change of activity. And stimulation alone changes activity, which is why the control groups matter most.

## The CL1

Cortical Labs sells the CL1, a device with a 64-channel array and life support for the culture. Programs in Python read spikes and send pulses through the CL API. The company publishes documentation, a simulator (cl-sdk) and example programs [20]. The simulator makes random spikes or replays a recording. It does not react to pulses.

NeuroScope reads its recordings, shows live data, and writes programs for its API. It was checked with the simulator only.

## Other directions

- **Organoid intelligence** wants to use three-dimensional brain organoids, and to discuss the ethics from the beginning [21].
- **Reservoir computing** with an organoid used the living network as a fixed, complicated filter and trained only an ordinary program behind it [22]. There, what learned the task was mostly the program.

## What does the neurons' work, and what does the computer's?

Ask this about every demonstration, also about the ones in this lab:

1. Who encodes the problem into pulses? If the code already holds the answer, nothing is left to learn.
2. Who decodes the spikes? A trained decoder can solve a task that the culture ignores.
3. Would noise, a shuffled culture or a dead one score as well?
4. Does the score depend on the feedback?

## Ethics

Cells for such work come from animals or from donated human stem cells and need consent and approval. Today's cultures are tiny compared with any brain, and there is no evidence that they feel anything. The question becomes more serious as systems grow, so the people who build them should keep asking it. Words matter: *learn*, *play* and *want* are easily read as more than was measured.

## Why this lab no longer has Pong

Earlier versions of NeuroScope taught a simulated network Pong, after DishBrain. The lab now uses tasks from quantum physics in its place. The loop, the kinds of feedback and the controls are the same.

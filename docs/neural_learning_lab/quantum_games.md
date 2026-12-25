# The quantum games, from zero

Two games of the Neural Behavior Lab and of **Teach the Neurons** are about quantum physics: the **double slit** (in Turkish *çift yarık deneyi*) and **Unlock the qubit**. The first is one of the most famous experiments in physics. The second was made for NeuroScope.

> The network learns a **task**. It does not understand physics. The electrons and the qubit are computed with textbook formulas on an ordinary computer. Nothing in the simulated network is quantum, and the games make no claim that nerve cells use quantum effects.

## The double slit

### The experiment

Take a wall with two narrow slits next to each other and a screen behind it. Send electrons at it, **one at a time**.

- Each electron makes **one dot** on the screen, like a tiny ball.
- After thousands of electrons the dots form **stripes**: places with many dots, and dark places with almost none.

Balls would make no stripes. Waves do: where the waves from both slits arrive in step, they add up, and where they arrive out of step, they cancel. But here only one electron was on its way at any time. So each one behaves like a wave that passes **both** slits, and yet it is found in **one** place.

Tonomura and others filmed how such a pattern grows dot by dot in 1989 [14]. Bach and others did the experiment with two real slits that they could open and close, with about one electron per second, in 2013 [15]. NeuroScope uses the size of their slits: 50 nm wide, 280 nm apart, with electrons of 600 eV.

### What watching does

Now let something record which slit each electron took. The stripes **disappear**. Only a smooth hill is left.

This does not need a person who looks. It is enough that the path leaves a trace anywhere: in a detector, an atom, a photon. "Watched" means "the path is recorded somewhere".

There is also a middle. If the path is known a little, the stripes fade a little. The rule is

> (contrast of the stripes)² + (knowledge of the path)² is at most 1 [16].

Move the slider **How well is the path watched?** on the page and see it happen.

### The formula

With *x* as the place on the screen, counted in stripes, and *D* as the knowledge of the path from 0 to 1:

```
chance(x)  ~  S(x) * (1 + sqrt(1 - D²) * cos(2 pi x)) / 2
S(x)       =  (sin(u) / u)²  with  u = pi x * width / distance
```

S is the smooth hill that one slit makes. The cosine is the stripes. For D = 1 the stripes vanish.

### The game

1. A coin decides whether the path is watched.
2. Twelve electrons land by the formula.
3. The screen has eight zones. Each one is a sensory electrode and gets one pulse for each electron that landed there.
4. The network answers *stripes* or *no stripes*, and is told whether that was right.

Zones 1, 4, 5 and 8 lie on bright stripes. Without watching they get about 82% of the electrons, with watching about 50%. A good answer therefore means comparing those zones with the others. The network has to find that out by feedback alone.

**Nobody can always be right.** Twelve dots can look like stripes by chance. A perfect player who knows both formulas is right in 88% of the cases. Guessing gives 50%. With the standard settings the simulated networks reach about 75%.

## Unlock the qubit

### What a qubit is

A bit is 0 or 1. A **qubit** is a quantum system that also gives only two answers when it is measured, here called up and down. Before that, its state can point in **any direction** between them.

- **Turning** a qubit changes the direction. In theory that is exact. In real quantum computers, short pulses do it with small errors.
- **Measuring** forces an answer. The closer the direction is to up, the more likely the answer up. Afterwards the qubit **is** what it answered, and the old direction is gone.

For an angle θ from up, the chance is

```
chance of up = cos²(θ / 2)
```

| Angle | 0° | 45° | 90° | 135° | 180° |
|---|---|---|---|---|---|
| Chance of up | 100% | 85% | 50% | 15% | 0% |

One measurement never tells the angle [17]. That would take many qubits that were prepared alike.

### The game

A lock opens only if the qubit answers up.

1. A qubit is prepared at one of eight angles. One sensory electrode says which. The network is **told** the angle because it is known how the qubit was prepared, not because it was measured.
2. The network turns it by 45 degrees to the left or right, or measures it.
3. A turn towards up is good, a turn away is bad. A measurement is good if the answer is up. Then a new qubit comes.

Whoever measures at once opens half of the locks. The best way is to turn until the qubit points up, and only then measure. Then the lock always opens. With the standard settings the simulated networks go from about 50% good moves, when they know nothing, to about 90%.

This is, in small, how a quantum computer works: turn the qubits so that the right answer becomes likely, and measure at the very end.

### What is left out

Real qubits lose their state with time, and turns and measurements have errors. Also, a general direction needs two angles (the *Bloch sphere*). The game stays in one plane.

## Common misunderstandings

| You may hear | Better |
|---|---|
| "The electron knows that we look" | A record of the path, not a mind, removes the stripes |
| "The electron splits into two halves" | One never finds half an electron. The *wave*, which gives the chances, passes both slits |
| "A qubit is 0 and 1 at the same time" | It has one definite direction, which gives chances for 0 and 1 |
| "The neurons understand quantum physics now" | They got better at sorting pulses that a formula made |
| "So the brain is a quantum computer" | Nothing here says so. Brain cells are modelled here with ordinary chance |

## Try this

1. Set the electrons to 12 and look at the dots. Would you see stripes? This is all that the network gets.
2. Set the watching to 50%. Are the stripes half gone? Read the contrast below the chart: 87% is left.
3. Run the double slit with **How much one feedback can change** at zero. The score should stay at 50%.
4. In the reward page, open **Connections**. After a good session, zones 1, 4, 5 and 8 drive *stripes*.

"""
What every method does, assumes and cannot show.

The interface shows these texts beside the results, and docs/METHODS.md
is generated from them (``python -m neuroscope methods
docs/METHODS.md``).
"""

from __future__ import annotations

from dataclasses import dataclass

DISCLAIMER = (
    "NeuroScope is research software. It is not a medical device and must "
    "not be used for diagnosis or treatment. Connectivity results describe "
    "statistical association, not physical connections or cause. Simulated "
    "data is labelled and does not come from living neurons."
)

REFERENCES = {
    "welch": ("Welch 1967", "https://doi.org/10.1109/TAU.1967.1161901"),
    "widmann": (
        "Widmann et al. 2015",
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC4506207",
    ),
    "donoghue": (
        "Donoghue et al. 2020",
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC8106550",
    ),
    "babadi": (
        "Babadi and Brown 2014 (Massachusetts General Hospital, Harvard "
        "Medical School, MIT)",
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC5084918",
    ),
    "quiroga": (
        "Quiroga et al. 2004", "https://authors.library.caltech.edu/13699",
    ),
    "shinomoto": (
        "Shinomoto et al. 2009",
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC2701610",
    ),
    "cotterill": (
        "Cotterill et al. 2016",
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC4969396",
    ),
    "bakkum": (
        "Bakkum et al. 2014",
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC3915237",
    ),
    "bastos": (
        "Bastos and Schoffelen 2016",
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC4705224",
    ),
    "cohen": (
        "Cohen and Kohn 2011",
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC3586814",
    ),
    "cutts": (
        "Cutts and Eglen 2014",
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC4205553",
    ),
    "lachaux": (
        "Lachaux et al. 1999",
        "https://doi.org/10.1002/(SICI)1097-0193(1999)8:4"
        "%3C194::AID-HBM4%3E3.0.CO;2-C",
    ),
    "vinck": (
        "Vinck et al. 2011", "https://pubmed.ncbi.nlm.nih.gov/21276857/",
    ),
    "chu": (
        "Chu et al. 2012 (Massachusetts General Hospital, Boston "
        "University)",
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC3361717",
    ),
    "rubinov": (
        "Rubinov and Sporns 2010",
        "https://doi.org/10.1016/j.neuroimage.2009.10.003",
    ),
    "cunningham": (
        "Cunningham and Yu 2014",
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC4433019",
    ),
    "kagan": (
        "Kagan et al. 2022 (Cortical Labs)",
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC9747182",
    ),
    "williams": ("Williams 1992", "https://doi.org/10.1007/BF00992696"),
    "fremaux": (
        "Frémaux and Gerstner 2016",
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC4717313",
    ),
    "wilson": (
        "Wilson and McNaughton 1994", "https://pubmed.ncbi.nlm.nih.gov/8036517/",
    ),
    "hinard": (
        "Hinard et al. 2012",
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC6621272",
    ),
}


@dataclass(frozen=True)
class Method:
    title: str
    basis: str
    assumes: str
    limits: str
    references: tuple[str, ...] = ()


METHODS: dict[str, Method] = {
    "filtering": Method(
        "Filtering",
        "Butterworth filter in second-order sections, run forwards and "
        "backwards. That cancels the time shift and doubles the attenuation "
        "at the cutoff to 6 dB. The notch is a narrow band-stop filter at "
        "the mains frequency.",
        "Evenly spaced samples without gaps. Every cutoff lies below half "
        "the sampling rate.",
        "Filters cause ringing next to sharp events, and running backwards "
        "spreads an event to before it happened. A notch also removes real "
        "signal at its frequency.",
        ("widmann",),
    ),
    "reference": Method(
        "Common reference",
        "The median (or mean) over channels is subtracted at every sample.",
        "Noise is the same on all channels, and few channels are active at "
        "the same moment.",
        "It changes every correlation between channels, and synchronous "
        "activity is partly removed. Leave out ground, reference and bad "
        "channels.",
    ),
    "artifacts": Method(
        "Artifact detection",
        "A stretch is marked if it lies more than k robust standard "
        "deviations (1.4826 x MAD) from the channel's median, or stays "
        "exactly constant for 20 ms. At 20 kHz or more, events 0.1 to 1.5 ms "
        "wide are kept, because spikes have that width.",
        "Most of the recording is clean, so that median and MAD describe it.",
        "Slow drifts, small artifacts and artifacts shaped like spikes are "
        "missed. Large real activity in EEG can be marked. Replaced samples "
        "are not data, so check the marked stretches before removing them.",
    ),
    "normalization": Method(
        "Normalization",
        "z-score: (x - mean) / SD. Robust z-score: (x - median) / "
        "(1.4826 x MAD). Min-max: scaled to 0 to 1.",
        "The spread of a channel is steady over the recording.",
        "The unit is lost. Do not compare amplitudes afterwards.",
    ),
    "quality": Method(
        "Signal quality",
        "RMS = sqrt(mean((x - median)^2)). Noise level = robust SD of "
        "sample-to-sample steps / sqrt(2). Signal-to-noise = 20 log10(RMS / "
        "noise level). Mains ratio = power within 1 Hz of the mains "
        "frequency over the median power 3 to 8 Hz away. Spike SNR = median "
        "spike amplitude / noise SD in the spike band.",
        "Fast noise is independent from sample to sample. A low-pass filter "
        "breaks this and makes the noise look too small.",
        "The verdict uses starting values (1% and 10% artifacts, mains ratio "
        "10, noise 3 times other channels), not validated limits. It rates "
        "the signal, not the health of the cells. There is no agreed "
        "definition of signal-to-noise for raw neural signals.",
    ),
    "spectrum": Method(
        "Power spectrum (Welch) and FFT",
        "The signal is cut into Hann-windowed segments with 50% overlap, and "
        "their periodograms are averaged. The unit is signal unit squared "
        "per Hz. The frequency step is 1 / segment length. The FFT view "
        "shows the amplitude of the whole stretch without averaging.",
        "The signal is roughly stationary within a segment.",
        "Longer segments give finer steps but noisier estimates. The highest "
        "point is not always a rhythm: noise has one too, often at the "
        "lowest frequency.",
        ("welch", "babadi"),
    ),
    "bands": Method(
        "Band power",
        "The power spectrum is integrated over each band. Relative power is "
        "the share of the total over all bands shown.",
        "Bands are fixed, and the hardware passes these frequencies.",
        "Band power mixes rhythms with the background that falls with "
        "frequency, so a change in the background can look like a change in "
        "a rhythm. Band names come from EEG. In cultures they only label "
        "frequency ranges.",
        ("donoghue",),
    ),
    "spectrogram": Method(
        "Spectrogram",
        "Power spectra of overlapping Hann windows, in decibels.",
        "The signal is roughly stationary within a window.",
        "A window of T seconds has a frequency step of 1/T Hz and blurs "
        "changes faster than T.",
        ("babadi",),
    ),
    "spike_detection": Method(
        "Spike detection",
        "The signal is filtered to 300-3000 Hz. A spike is a peak beyond k "
        "times the noise SD, estimated as median(|x|) / 0.6745. After each "
        "spike, the channel is skipped for the refractory time.",
        "Noise is roughly Gaussian and spikes are rare. The sampling rate is "
        "10 kHz or more.",
        "One electrode can pick up several cells, so results are per channel "
        "and not per neuron. For ideal noise at 25 kHz, false detections are "
        "about 0.8 per second and channel at k = 4 and 0.007 at k = 5. Never "
        "use it on EEG.",
        ("quiroga",),
    ),
    "firing": Method(
        "Firing rate and inter-spike intervals",
        "Rate = spikes / duration. CV = SD / mean of the intervals: 0 is "
        "clock-like and about 1 is random (Poisson). LvR compares "
        "neighbouring intervals and corrects for a 5 ms refractory time.",
        "Firing is steady over the recording. LvR needs this less than CV.",
        "CV rises with slow changes in rate. LvR is shown from 50 intervals. "
        "The adaptation index is only a trend over the recording, because no "
        "stimulus is controlled.",
        ("shinomoto",),
    ),
    "bursts": Method(
        "Bursts of single channels",
        "MaxInterval: a burst starts at an interval up to 170 ms, ends above "
        "300 ms, lasts at least 10 ms and has at least 3 spikes. Bursts less "
        "than 200 ms apart are joined. Fixed interval: all neighbouring "
        "spikes are at most 100 ms apart, as in earlier NeuroScope versions.",
        "Intervals inside bursts are much shorter than between them.",
        "No burst detector suits every preparation. A fast channel can look "
        "like one long burst.",
        ("cotterill",),
    ),
    "network_bursts": Method(
        "Network bursts",
        "Spikes of all channels are merged. N spikes (10 by default) within a "
        "threshold time are part of a burst. The threshold is the valley in "
        "the histogram of the logarithm of these N-spike intervals. A burst "
        "also needs several active channels.",
        "Bursts and background separate into two groups of intervals.",
        "Without a clear valley, no bursts are reported. Chance groups with "
        "hardly more than N spikes can be listed as well, so check the "
        "smallest bursts or raise N. Channels that fire "
        "fast all the time can join separate bursts.",
        ("bakkum",),
    ),
    "propagation": Method(
        "Burst participation",
        "For every channel: the share of network bursts it fires in, how "
        "often its spike is the first, and its median delay after the start.",
        "Burst starts are detected to within a few milliseconds.",
        "Channels with a high rate join and lead by chance. An early channel "
        "is not shown to be the cause. The electrodes see only part of the "
        "culture.",
    ),
    "stimulus": Method(
        "Response to events",
        "Spikes are aligned to each event and counted per time bin. For "
        "every channel, the rate after an event is compared with the rate "
        "before it. z = mean change / its standard error.",
        "Events are independent and far enough apart for activity to return "
        "to its starting point.",
        "A stimulation pulse causes an electrical artifact, so the first "
        "milliseconds are left out. Many channels are tested, so some reach "
        "|z| = 2 by chance.",
    ),
    "correlation": Method(
        "Correlation",
        "Pearson: cov(x, y) / (SD(x) SD(y)). Spearman: Pearson on ranks. For "
        "spikes, on counts per time bin. Cross-correlation repeats this for "
        "every lag.",
        "Pearson measures linear relations. Values do not depend on time "
        "beyond the bin width.",
        "Spike-count correlation falls with low rates and short bins. "
        "Outliers, shared trends and a common reference raise it. A lag is "
        "not a direction of cause.",
        ("cohen",),
    ),
    "sttc": Method(
        "Spike time tiling coefficient (STTC)",
        "STTC = 1/2 [(PA - TB) / (1 - PA TB) + (PB - TA) / (1 - PB TA)]. PA "
        "is the share of A's spikes within dt of a B spike. TA is the share "
        "of time within dt of an A spike. It ranges from -1 to 1.",
        "Firing is steady over the recording.",
        "It depends on dt (50 ms by default). It is built not to depend on "
        "the firing rate. Shared network bursts raise it for all pairs.",
        ("cutts",),
    ),
    "coherence": Method(
        "Coherence",
        "|Sxy|^2 / (Sxx Syy), averaged over the band. 0 means unrelated and "
        "1 a fixed linear relation.",
        "The signals are stationary, with many independent segments.",
        "Unrelated signals give about 1/K for K independent segments, not 0. "
        "Signal spread and a shared reference create false coherence.",
        ("bastos",),
    ),
    "plv": Method(
        "Phase-locking value (PLV)",
        "|mean(exp(i (phase x - phase y)))|, with phases from the Hilbert "
        "transform of the band-passed signal. Here it is averaged over time "
        "instead of over repeated trials.",
        "The band is narrow enough for phase to have a meaning.",
        "Unrelated signals give about 0.89 / sqrt(K) for K independent "
        "samples. Signal spread and a shared reference raise it.",
        ("lachaux", "bastos"),
    ),
    "wpli": Method(
        "Debiased weighted phase lag index (wPLI)",
        "Based on the imaginary part of the cross-spectrum, weighted by its "
        "size, and corrected for the number of segments. Unrelated signals "
        "give about 0, and small negative values are normal.",
        "Links of interest have a time lag.",
        "It ignores links without a lag, also real ones. In return it is "
        "less sensitive to signal spread. Networks from EEG shorter than "
        "about 100 s vary a lot.",
        ("vinck", "chu"),
    ),
    "graphs": Method(
        "Connectivity graph",
        "Channels are linked when the size of their connectivity reaches the "
        "threshold. Degree is the number of links, clustering the share of "
        "linked neighbours, density the share of possible links in use.",
        "The threshold separates meaningful links from chance.",
        "Every graph number changes with the threshold and the channel set, "
        "so compare only graphs built the same way. Nodes are electrodes, "
        "not neurons, and links are not synapses.",
        ("rubinov",),
    ),
    "pca": Method(
        "Principal components",
        "Directions of greatest shared variation: the singular vectors of "
        "the centred activity matrix (time bins x channels). The effective "
        "dimension is 1 / sum(p^2) over the shares p of variance.",
        "Relations between channels are linear.",
        "Without scaling, the most active channels dominate. Channels that "
        "hardly fire add noise.",
        ("cunningham",),
    ),
    "clusters": Method(
        "Clusters of activity",
        "K-means on the component scores of time bins, with several starts "
        "and a fixed seed. The silhouette compares distances within and "
        "between groups.",
        "Groups are round and of similar size.",
        "K-means always returns groups, also from noise. A silhouette below "
        "about 0.25 means no clear structure. Groups are similar moments, "
        "not cell types.",
        ("cunningham",),
    ),
    "unusual": Method(
        "Unusual periods",
        "Activity is scaled per channel by median and MAD and combined over "
        "channels. A moment is listed when its robust z-score reaches the "
        "threshold.",
        "Most of the recording is typical.",
        "Unusual means different from the rest of this recording. It does "
        "not mean abnormal or disease. In a bursting culture the bursts "
        "themselves are listed.",
    ),
    "comparison": Method(
        "Comparing recordings",
        "The same measures are computed for every recording and shown side "
        "by side.",
        "Duration, sampling rate, filters, channels and settings match.",
        "Channels of one recording are not independent samples. One "
        "recording per condition cannot show that the condition caused a "
        "difference, so no p-values are given.",
    ),
    "closed_loop": Method(
        "Closed-loop experiments",
        "A rule counts the spikes of the trigger channels in a sliding "
        "window and asks for a pulse when the count is reached, at most once "
        "every gap. The control sends the same number of pulses at random "
        "times in the same phase, so the two differ only in whether the "
        "pulses follow the activity. The link is measured as the share of "
        "trigger spikes that a spike on the stimulated channels follows "
        "within 50 ms.",
        "Decisions are made at the end of each step, so a reaction is late "
        "by up to one step. The share counts a following spike whether or "
        "not the pulse caused it, which is why the control is needed.",
        "The network is NeuroScope's own invention and was fitted to no "
        "data, so the numbers describe the rule and the model, not living "
        "neurons. Repeats with other random activity show the chance "
        "variation but are not a statistical test, and both runs of a pair "
        "start from the same spontaneous activity.",
    ),
    "lesson": Method(
        "Teaching a simulated network",
        "Eight sensory electrodes drive two or three groups of motor "
        "electrodes through connections between 0 and 1. Motor spikes are "
        "Poisson counts, and the busiest group decides the move. Feedback "
        "changes each connection by the product of its recent input and the "
        "motor spikes above or below their expected number: up after a good "
        "move, down after a bad one. This is the rule REINFORCE for Poisson "
        "units, a three-factor rule. The first control gets feedback with "
        "the same timing in its own game and the same share of good "
        "outcomes, but at random. The second gets none.",
        "That orderly pulses strengthen recent connections and noise weakens "
        "them. This is put in by hand.",
        "The network has no spontaneous bursts, delays or connections "
        "between motor electrodes, and was fitted to no data. A learning "
        "curve shows that the rule works, not that living cells use it or "
        "how fast they would learn.",
        ("kagan", "williams", "fremaux"),
    ),
    "pianists": Method(
        "Simulated cultures that practise and sleep",
        "At every step, one sense for the harmony and one for the place in "
        "the triplet are pulsed. Nine groups of three electrodes stand for "
        "nine keys, and the busiest group plays. The rule is that of "
        "teaching a simulated network, with rare outcomes weighted more. "
        "Every break takes away 60% of what is new in the connections. In "
        "sleep, the electrodes are silent and active in turn. In each active "
        "phase, four steps of the music run through the network, and each "
        "one moves 5% of what is new in the connections it uses to the part "
        "that breaks do not touch.",
        "That sleep protects memories by replaying them. Replay was seen in "
        "sleeping rats, and cortical cultures have a state that resembles "
        "sleep. That a culture replays a lesson is our assumption, and it is "
        "put in by hand.",
        "The advantage of sleep follows from the rule, so it is no evidence "
        "about sleep. The senses tell the network where it is in the music, "
        "so it learns which key belongs to which place, not to remember a "
        "sequence. No value was fitted to data.",
        ("williams", "wilson", "hinard"),
    ),
    "composer": Method(
        "The artificial network that composes",
        "One recurrent layer of 40 units with the hyperbolic tangent, and "
        "three softmax outputs: the triplets, the bass and the tune. It gets "
        "the last note of each part and the place in the bar, and is trained "
        "to predict the next step by backpropagation through time and Adam. "
        "To compose, it draws each note from its own prediction. The "
        "temperature is called freedom.",
        "That a piece of music can be cut into steps of a triplet.",
        "It has seen twelve bars of one piece, and none were held back for a "
        "test. Its accuracy is therefore memory, not musical skill. More "
        "freedom gives more new bars and more wrong notes.",
    ),
}


def as_markdown() -> str:
    """The text of docs/METHODS.md."""
    lines = [
        "# Methods",
        "",
        "Mathematical basis, assumptions, limits and references of every "
        "analysis in NeuroScope. This file is generated from "
        "`neuroscope/core/methods.py`, which also supplies the notes in the "
        "app. Do not edit it by hand.",
        "",
        f"> {DISCLAIMER}",
        "",
        "Defaults are starting points for a first look, not validated "
        "settings. Tune them for your preparation and report them.",
        "",
    ]
    for method in METHODS.values():
        lines += [
            f"## {method.title}", "",
            f"**Basis.** {method.basis}", "",
            f"**Assumes.** {method.assumes}", "",
            f"**Limits.** {method.limits}", "",
        ]
        if method.references:
            links = [
                f"[{REFERENCES[r][0]}]({REFERENCES[r][1]})"
                for r in method.references
            ]
            lines += ["**References.** " + "; ".join(links) + ".", ""]
    lines += [
        "## About the references",
        "",
        "Papers with authors at Harvard-affiliated hospitals or Boston "
        "University are cited for their methods only. NeuroScope is not "
        "connected to these institutions and contains none of their data.",
        "",
    ]
    return "\n".join(lines)

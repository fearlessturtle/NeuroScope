import numpy as np
import pandas as pd
import pytest

from neuroscope.core import connectivity as links
from neuroscope.core import dynamics
from neuroscope.core import network_analysis as net
from neuroscope.core import spike_analysis as sa
from neuroscope.core.propagation import burst_participation
from neuroscope.core.stimulus import (
    merge_events,
    peristimulus_histogram,
    stimulus_response,
    usable_events,
)
from neuroscope.integrations.synthetic import synthetic_mea


def train(times, channel=0):
    return pd.DataFrame({"timestamp_s": times, "channel": channel})


def test_detection_finds_the_true_spikes(mea):
    found, waveforms = sa.detect_spikes(mea.signals, 25_000)
    matched = 0
    for channel, group in mea.spikes.groupby("channel"):
        mine = found[found["channel"] == channel]["timestamp_s"].to_numpy()
        gaps = np.abs(group["timestamp_s"].to_numpy()[:, None] - mine)
        matched += (gaps.min(axis=1) < 0.0005).sum()
    assert matched / len(mea.spikes) > 0.97
    assert len(found) < 1.05 * len(mea.spikes)
    assert len(waveforms) > 0.95 * len(found)


def test_detection_in_noise_finds_almost_nothing():
    noise = np.random.default_rng(0).normal(0, 5, (250_000, 4))
    found, _ = sa.detect_spikes(noise, 25_000, threshold_sd=5)
    assert len(found) < 10


def test_detection_refuses_slow_signals(eeg):
    with pytest.raises(ValueError):
        sa.detect_spikes(eeg.signals, eeg.sampling_rate_hz)


def test_intervals_and_rates(spikes):
    isi = sa.calculate_isi(spikes)
    assert (isi[isi["channel"] == 1]["isi_ms"] - 500).abs().max() < 1e-6
    rates = sa.firing_rate_statistics(spikes, 10).set_index("channel")
    assert rates.loc[8, "mean_rate_hz"] == 1.0
    assert rates.loc[8, "cv_isi"] == pytest.approx(0, abs=1e-9)


def test_local_variation_of_random_and_regular_firing():
    random = np.random.default_rng(1)
    poisson = train(np.cumsum(0.005 + random.exponential(0.1, 20_000)))
    regular = train(np.arange(100) * 0.1)
    assert sa.local_variation(poisson)["lvr"][0] == pytest.approx(1, abs=0.1)
    assert sa.local_variation(regular)["lvr"][0] == pytest.approx(0, abs=1e-6)
    assert np.isnan(sa.local_variation(train([0, 1, 2]))["lvr"]).all()


@pytest.mark.parametrize("find", [
    lambda s: sa.detect_bursts(s, 100, 3), sa.detect_bursts_max_interval,
])
def test_channel_bursts(find):
    times = np.concatenate([
        [1.0, 1.02, 1.04, 1.06], [4.0], [7.0, 7.03, 7.05, 7.08],
    ])
    bursts = find(train(times))
    assert bursts["spike_count"].tolist() == [4, 4]
    assert bursts["start_s"].tolist() == [1.0, 7.0]


def test_network_bursts_match_the_truth():
    recording = synthetic_mea(30, 32, include_signals=False)
    truth = recording.source_metadata["ground_truth"]["network_bursts"]
    loose = net.detect_network_bursts(recording.spikes)
    # Chance groups can appear, but only with hardly more than 10 spikes.
    assert (loose["spike_count"] > 15).sum() == len(truth)
    assert len(loose) <= len(truth) + 2
    bursts = net.detect_network_bursts(recording.spikes, min_spikes=15)
    assert len(bursts) == len(truth)
    np.testing.assert_allclose(
        bursts["start_s"], [b["start_s"] for b in truth], atol=0.05
    )
    summary = net.network_burst_summary(recording.spikes, bursts, 30)
    assert summary["mean_interval_s"] == pytest.approx(2.85, abs=0.1)

    part = burst_participation(recording.spikes, bursts, list(range(32)))
    assert part["bursts_led"].sum() >= len(bursts)
    # Each half of the channels takes part in its own half of the bursts.
    assert part["joined_percent"].between(40, 100).all()


def test_no_network_bursts_in_steady_firing():
    recording = synthetic_mea(30, 32, burst_interval_s=None,
                              include_signals=False)
    assert net.detect_network_bursts(recording.spikes).empty


def test_bins_cover_the_whole_recording(spikes):
    counts = net.channel_activity_matrix(spikes, 1.0, 0.0, 20.0)
    assert len(counts) == 20
    assert counts.to_numpy().sum() == len(spikes)
    assert (counts.iloc[11:].to_numpy() == 0).all()


def test_rate_anomaly():
    steady = np.arange(0, 60, 0.1)
    times = np.sort(np.concatenate([steady, np.linspace(30, 30.9, 100)]))
    found = net.detect_rate_anomalies(train(times))
    assert found["window_start_s"].round().tolist() == [30]


def test_empty_and_single_spikes_do_not_crash():
    empty = train([])
    assert net.network_summary(empty)["total_spikes"] == 0
    assert sa.calculate_isi(empty).empty
    one = train([1.0], 3)
    assert sa.calculate_isi(one).empty
    assert np.isnan(
        net.network_synchronization_index(one)["synchronization_index"]
    )


def test_response_to_stimuli_is_found_on_the_right_channels():
    recording = synthetic_mea(40, 16, burst_interval_s=None,
                              include_signals=False, stimulus_interval_s=0.7)
    events = usable_events(
        recording.events["timestamp_s"], 0, 40, 0.2, 0.2
    )
    table = stimulus_response(recording.spikes, events, list(range(16)))
    table = table.set_index("channel")
    true = recording.source_metadata["ground_truth"]["responding_channels"]
    assert sorted(table.index[table["z_score"] > 5]) == true
    assert table.loc[true, "median_latency_ms"].between(12, 40).all()

    histogram, single = peristimulus_histogram(
        recording.spikes, events, 0.2, 0.2, 5
    )
    peak = histogram.loc[histogram["rate_hz"].idxmax(), "time_ms"]
    assert 14 < peak < 41
    assert histogram["spike_count"].sum() == len(single)


def test_events_are_merged_and_cut():
    assert merge_events([1.0, 1.005, 1.01, 3.0], 0.01).tolist() == [1.0, 3.0]
    assert usable_events([0.1, 5, 9.9, np.nan], 0, 10, 0.2, 0.2).tolist() == [5]
    with pytest.raises(ValueError):
        stimulus_response(train([1.0]), np.array([1.0]), [0])


def test_spike_time_tiling(spikes):
    matrix = links.spike_time_tiling(spikes, 0.05, 0, 10)
    assert matrix.loc[1, 2] == pytest.approx(1)
    assert matrix.loc[1, 8] < 0
    random = np.random.default_rng(0)
    apart = pd.concat([
        train(np.sort(random.uniform(0, 200, 1000)), c) for c in (0, 1)
    ])
    assert abs(links.spike_time_tiling(apart, 0.05, 0, 200).loc[0, 1]) < 0.05


def test_measures_tell_coupled_from_uncoupled(eeg):
    data, ids, band = eeg.signals, eeg.channel_ids, (8, 12)
    wpli = links.debiased_wpli(data, ids, 250, band)
    coherence, _ = links.coherence(data, ids, 250, band)
    plv = links.phase_locking_value(data, ids, 250, band)
    for matrix in (wpli, coherence, plv):
        assert matrix.loc[0, 1] > 0.8
        np.testing.assert_allclose(matrix, matrix.T)
    assert abs(wpli.loc[0, 7]) < 0.2
    assert coherence.loc[0, 7] < 0.2
    assert plv.loc[0, 7] < 0.4


def test_lag_and_its_direction():
    random = np.random.default_rng(0)
    first = random.normal(size=2000)
    second = np.roll(first, 7)
    lags, values = links.cross_correlation(first, second, 20)
    assert lags[values.argmax()] == 7


def test_graph_numbers():
    matrix = pd.DataFrame(
        [[1, .9, .9, 0], [.9, 1, -.8, 0], [.9, -.8, 1, .1], [0, 0, .1, 1]],
        index=[1, 2, 3, 4], columns=[1, 2, 3, 4],
    )
    graph = links.build_graph(matrix, 0.5)
    overall, nodes = links.graph_metrics(graph)
    assert overall["connections"] == 3
    assert overall["density"] == pytest.approx(0.5)
    assert nodes.set_index("channel").loc[4, "degree"] == 0
    assert graph.edges[2, 3]["correlation"] == -0.8


def test_silent_channel_gives_no_false_link():
    data = np.random.default_rng(0).normal(size=(500, 3))
    data[:, 1] = 0
    matrix = links.correlation(data, [0, 1, 2])
    assert not matrix.loc[0, 1] > 0
    links.build_graph(matrix, 0.0)


def test_components_and_clusters():
    random = np.random.default_rng(0)
    centres = np.array([[0, 0, 0, 0], [8, 8, 0, 0], [0, 0, 8, 8]])
    labels = np.repeat([0, 1, 2], 100)
    data = centres[labels] + random.normal(size=(300, 4))
    parts = dynamics.principal_components(data, [0, 1, 2, 3], 2)
    assert parts.explained[:2].sum() > 0.9
    found, tried = dynamics.cluster_activity(parts.scores)
    assert len(set(found)) == 3
    assert tried["silhouette"].max() > 0.6
    for group in range(3):
        assert len(set(found[labels == group])) == 1


def test_noise_has_a_low_silhouette():
    noise = np.random.default_rng(0).normal(size=(500, 3))
    _, tried = dynamics.cluster_activity(noise)
    assert tried["silhouette"].max() < 0.35


def test_unusual_period_is_listed():
    data = np.random.default_rng(0).normal(size=(200, 5))
    data[120] += 30
    found = dynamics.unusual_periods(
        data, [0, 1, 2, 3, 4], np.arange(200) / 10, 8
    )
    assert found["time_s"].tolist() == [12.0]

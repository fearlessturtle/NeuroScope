"""
Try the Cortical Labs SDK for a few seconds.

Run ``python -m neuroscope.integrations.cortical_labs.check_sdk``. It only
reads. On a computer without a CL1 the SDK runs its simulator.
"""

from __future__ import annotations

from neuroscope.integrations.cortical_labs.cl_adapter import (
    collect_recording,
    status,
)


def main(duration_s: float = 5) -> int:
    found = status()
    print(f"Cortical Labs SDK: {found.state}. {found.message}")
    if not found.usable:
        return 1
    try:
        recording = collect_recording(duration_s)
    except Exception as error:
        print(f"Reading failed: {type(error).__name__}: {error}")
        return 1
    print(f"Origin:        {recording.origin.upper()}")
    print(f"Channels:      {recording.channel_count}")
    print(f"Sampling rate: {recording.sampling_rate_hz:,.0f} Hz")
    print(f"Duration:      {recording.duration_s:.2f} s")
    print(f"Spikes:        {len(recording.spikes):,}")
    print(f"Waveforms:     {len(recording.waveforms):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

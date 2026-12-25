"""Facts about the CL1 electrode array, from the official documentation."""

from __future__ import annotations

import pandas as pd

CHANNEL_COUNT = 64

# Stated for read() in the CL API documentation. Recordings carry their own
# value in the uV_per_sample_unit attribute, which is used when present.
UV_PER_SAMPLE_UNIT = 0.195

GROUND_CHANNELS = (0, 7, 56, 63)
REFERENCE_CHANNELS = (4,)

# Limits of cl.StimDesign and of Neurons.stim() in cl-sdk 1.0.1.
NOT_STIMULABLE = GROUND_CHANNELS + REFERENCE_CHANNELS
MAX_CURRENT_UA = 9.0
MAX_PHASE_CHARGE_NC = 3.0
PULSE_STEP_US = 20


def channel_table(channel_count: int = CHANNEL_COUNT) -> pd.DataFrame:
    """Grid position and role of every channel. Numbered down the columns."""
    channels = range(channel_count)
    known = channel_count == CHANNEL_COUNT
    return pd.DataFrame({
        "channel": channels,
        "row": [c % 8 if known else None for c in channels],
        "col": [c // 8 if known else None for c in channels],
        "role": [
            "ground" if known and c in GROUND_CHANNELS
            else "reference" if known and c in REFERENCE_CHANNELS
            else "recording"
            for c in channels
        ],
    })

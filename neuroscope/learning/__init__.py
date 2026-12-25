"""
The Neural Learning Lab: experiments on how networks change with stimulation.

    stimuli.py      stimulus patterns and their limits
    protocol.py     phases and trials of one culture
    culture.py      a simulated culture whose ways of changing can be switched off
    responses.py    what followed every stimulus
    metrics.py      learning-related measures, each with its definition
    decoding.py     can the responses tell the stimuli apart?
    statistics.py   comparisons with the culture as the unit
    experiments/    the six experiments
    behavior/       games that a network controls
    engine.py       runs an experiment and gives a session
    sessions.py     sessions on disk, and comparisons between them
    files.py        export of a session
    program.py      a protocol as a program for the CL API
    recorded.py     the same analysis for a recording made with that program

``learning`` uses ``core`` for analysis and the CL1 layout for its limits. It
never sends a pulse to a device.
"""

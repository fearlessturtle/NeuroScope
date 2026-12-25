# Contributing

1. Install the project and the test packages as described in the README.
2. Keep to the rules in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
3. For a new method, add its basis, assumptions, limits and references to `neuroscope/core/methods.py`, then run `python -m neuroscope methods docs/METHODS.md`.
4. Add a test with a known answer and run `python -m pytest`.

Never commit recordings you may not share, personal data, passwords or keys.

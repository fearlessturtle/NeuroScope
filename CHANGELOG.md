# Changelog

## 7.3.1

- **Piano exhibition**, a button in the 3D world, opens [The Conscious Machine](https://fearlessturtle.github.io/player-piano/).
- Learning experiments through the CL simulator no longer hang on Windows.

## 7.3.0

**New**

- **Neurons at the Piano**, a page of the Neural Learning Lab. Simulated cultures learn four bars of a sonata from feedback, against three control groups, and sleep between the lessons.
- A recurrent neural network written from scratch in NumPy learns the same sonata and composes.
- Any recording with spikes, such as one from a CL1, can choose the keys.
- `python -m neuroscope piano` runs both networks without the app.

## 7.2.3

- Shorter comments and docstrings. Nothing in the app changes.

## 7.2.2

- Comments in the code are shorter. Nothing in the app changes.

## 7.2.1

- Pixel no longer makes sounds.

## 7.2.0

**New**

- Nova and Pixel are detailed models with skeletons, built with Blender by the scripts in `tools/pals/`: strands of hair, a coat with folds, fingers, soft fur, whiskers, a tail that swings. Eyes, mouths and the light of the wings are still drawn by the app.
- Pixel circles around Nova while she flies, and now and then on the ordinary pages.
- Pixel makes sounds when you click on something.
- **Neural Learning Lab**, a group of ten pages: six experiments with control groups and statistics, a behavior lab with four games, a history of sessions, and the science behind it in ten documents.
- Two games about quantum physics: the **double slit** and **Unlock the qubit**.
- `python -m neuroscope learn` runs the experiments without the app.
- Protocols as programs for the CL API, runs inside the simulator of cl-sdk, and analysis of its recordings.

**Changed**

- **Teach the Neurons**, the station in the 3D world and the program for the CL API use the double slit. Neural Pong is gone.

**Fixed**

- Pixel no longer leaves the screen for a moment when flying to the right on an ordinary page.

## 7.1.0

- New character: Nova, a small winged engineer, replaces the one of 7.0. She is drawn in code, so there is no model file to load.
- New companion: Pixel the cat. It greets you, flies beside Nova, and explains what is on the screen when you click it, press C, or rest the pointer on it.
- Pixel is on all other pages too, where it also flies to the charts and numbers that it explains. Settings, Appearance turns it off.
- The world lowers its detail sooner on slow computers.

## 7.0.0

- The 3D world is a laboratory in blue, gray and black. You fly through it as a winged character.
- The world draws much faster on built-in graphics: glow is painted instead of computed, and the resolution follows the speed of the computer. The other 3D scenes gain from this too.
- New page **Teach the Neurons**: a simulated network learns Pong, a search for food, or shapes, against two control groups. It includes a Pong program for the CL API.
- **What Everything Means** starts from zero, with ten illustrated steps, and explains how to read every chart.
- The app is set in the type of code. The green look of 6.0 is under Settings, Appearance.

## 6.0.0

**New**

- **The 3D World** opens the app: a full-screen electrode array that you fly over with a small probe. Columns show the firing rates and flash at every recorded spike. Around the array, a place for each analysis shows its result and opens its page. There is a guided tour, a map, touch controls, and the sound of the spikes.
- **What Everything Means**: what the app is for, how a pulse becomes a result, every page in plain words, a dictionary and common questions. The same texts are in the world.
- Colours of fluorescence microscopy throughout.

**Changed**

- The app opens in the 3D world. **Simple view** leads to the Dashboard. The looks of 5.2 and 5.1 are under Settings, Appearance.

Calculations, results, files and exports are as in 5.2.

## 5.2.0

**New**

- 3D scenes with three.js on the opening page, the dashboard, 3D Neural Visualization, Neural Network Analysis and the Experiment Builder. They show the same values, positions and links as the Plotly views, and can replay the recorded spikes. They need no internet.
- A new look, with a switch back to the look of 5.1 under Settings, Appearance.

Calculations, results, files and exports are as in 5.1.

## 5.1.0

**New**

- **Guide**: what NeuroScope is for, and three walkthroughs for a first session.
- **Case Study: Closing Your Eyes**: alpha power with eyes open against eyes closed in 30 people of a public EEG dataset, with the method, the test and the limits. `python -m neuroscope case-study` repeats it.
- **Experiment Builder**: closed-loop rules ("when this channel fires, stimulate that one") run against a control on NeuroScope's response model or inside the cl-sdk simulator. Plans can be saved, and downloaded as a program that uses only the CL API. Experiments never run on a physical CL1.
- **Demo mode** and the files for a public online demo, without `cl-sdk`.

## 5.0.0

**New**

- One data model for all sources, which keeps origin, history and metadata.
- Sources: Open Ephys files and live data, Mentalab Explore files and live data, EDF, NumPy, voltage tables with a column per channel, and the raw signal and stimulation times of CL1 files.
- Signal cleaning with notch, common reference, artifact removal, normalization and downsampling. Channel quality with reasons.
- Welch and FFT spectra, band power, spectrogram.
- Spike detection, MaxInterval bursts, LvR, responses to stimuli.
- Spike time tiling, coherence, phase locking, wPLI, graph measures, network bursts and their first channels, PCA, clusters, unusual periods.
- 3D view of the array with activity, links and playback. Comparison of recordings.
- Export to NumPy, JSON, PNG, PDF and zip. Command line reports.
- Notes on basis, assumptions and limits beside each result.

**Fixed**

- The spectrum could not show rhythms below about 100 Hz at 25 kHz. A 10 Hz wave was reported as 97.66 Hz.
- Artifact detection marked spikes as artifacts.
- Live recording placed spikes and waveforms on different clocks, and lost data between chunks.
- Firing rates per channel used the time between a channel's own first and last spike.

**Changed**

- Version 3 (`app.py`) and version 4 (`neuroscope/app.py`) are now one app. Start it with `python app.py`.
- Old module names point to the new places.
- `streamlit-autorefresh` is no longer needed. `matplotlib` is new.
- The app only accepts connections from the same computer.

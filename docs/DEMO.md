# The online demo

The demo lets people try NeuroScope in a browser without installing it. It is the same app in **demo mode**, which is safe to run on a public server.

| Works in the demo | Left out |
|---|---|
| Generated recordings, up to 10 s for an array, at 12.5 kHz | Devices and the simulator of `cl-sdk` |
| All analysis pages and exports | Opening recordings, by upload or by path |
| The case study with its saved results | Downloading datasets |
| The experiment builder, on NeuroScope's own model | |

Each visitor keeps the latest two recordings.

## Try it on your computer

```bash
python -m streamlit run demo/streamlit_app.py --server.address localhost
```

Without the last option, other computers in your network can open it too.

## Put it online with Streamlit Community Cloud

1. Push the repository to GitHub.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and create an app from the repository.
3. Set the main file to `demo/streamlit_app.py`.
4. In the advanced settings, choose Python 3.12 or newer.
5. Deploy it, open every page once, and put the link at the top of the README.

The host installs `demo/requirements.txt`, because a file beside the main file [comes first](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies). It leaves out `cl-sdk`. That package is licensed CC BY-NC 4.0, and it is not clear that this covers a public website.

## What to expect

- **It has not been deployed yet.** It was run from a clean installation of `demo/requirements.txt` on Linux, and every page was opened in a browser.
- One visitor who opened every page needed up to 760 MB of memory. Streamlit states [between 690 MB and 2.7 GB](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app) for an app, so several visitors at once may be too many.
- An app without visitors for 12 hours goes to sleep. A visitor can wake it.

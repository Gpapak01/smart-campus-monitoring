# Smart campus monitoring

Local Streamlit dashboard for the Office (0020) and Study Room (0036).
The application entry point is in `dashboard_mockup` despite the historical folder name.
Run all commands from this repository's root. No hardware connection is needed on the computer running the dashboard.

## Setup on Windows (PowerShell)

Use Python 3.13. The dependency versions match the development environment, including scikit-learn 1.6.1 for the saved models. Use only trusted copies of the model files because loading a joblib file can execute code.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run dashboard_mockup/app.py --server.address localhost
```

If Windows does not recognise `py`, use `python -m venv .venv` for the first command after checking that `python --version` reports Python 3.13. Alternatively, use the full path to your Python 3.13 executable. For example, with Anaconda installed in your home folder:

```powershell
& "$HOME\anaconda3\python.exe" -m venv .venv
```

Run the install and launch commands above with the environment's Python. Open the local address printed by Streamlit. Stop with Ctrl+C.

## Choose a data source

**Live KIOS is the default.** Without read credentials, the dashboard shows warnings rather than presenting simulated data as real. To try it without credentials, expand **Data & preview settings** below the room list, select **Demo** and choose a room and scenario. Click the room to see its cards and trend. Demo uses synthetic readings, condition flags and outlooks. It does not run the live door classifier.

For authorised live access, stop the app and create the following local file once:

```powershell
Copy-Item KIOS_KEYS.example.env KIOS_KEYS.local.env -Confirm
```

Fill in the two blank values in `KIOS_KEYS.local.env` with the corresponding **read-only** keys, then restart the app. Alternatively, set environment variables with the same names. Non-empty environment values take precedence. No Wi-Fi credentials or write keys are required. Never commit or distribute the local file.

Live operation needs a reachable KIOS service and recent data on the original channels. Historical coverage, sensor restarts and reading validity affect which assessments are available. The experimental VOC forecast uses a saved model for each room. The experimental door estimate is for the Study Room only. Occupancy is not a displayed live estimate.

## Code and checks

- `dashboard_mockup/app.py`: navigation, cards, charts and data selection.
- `dashboard_mockup/kios_data.py` and `review_dashboard_indicators.py`: retrieval, recent history and indicator rules.
- `dashboard_mockup/voc_forecast.py`, `room_states.py` and `door_display.py` in the same folder: predictions and door confirmation.
- `models/`: selected fitted models and manifests. The manifests describe the original experiments, not an inventory of this distribution.
- [LilyGO firmware](firmware/README.md): sensor acquisition, KIOS uploads, LoRa condition messages and the portable receiver. Building or flashing firmware is not required to run the dashboard.
- [Research code guide](RESEARCH.md): data preparation, training, comparisons and evaluation in Chapters 4 and 5. The dashboard uses saved models. It does not require the original training data or any training commands.

## Optional – Automated Software Tests

These checks do not require live credentials. You can skip them when launching the dashboard.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -p "test_dashboard*.py"
```

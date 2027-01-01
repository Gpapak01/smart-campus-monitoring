# Smart Campus Environmental Monitoring

For my Computer Science thesis at the University of Cyprus, I built a system that lets users compare indoor conditions in an office and a study room. A Streamlit dashboard shows live readings, historical trends and suggested checks. A portable LoRa receiver also shows study-room conditions without Wi-Fi.

[Try the demo](#try-the-demo) · [Read the thesis (PDF)](GEORGIOS_PAPAKLEOVOULOU_THESIS.pdf) · [Explore the experiments](RESEARCH.md)

**Note on the thesis:** The repository was private when the thesis was submitted. The access request mentioned in Appendix I.1 referred to the repository, not to live KIOS data.

![Dashboard comparing temperature, humidity, particle levels and VOC response in both rooms, with a door estimate for the study room](docs/images/dashboard.png)

## From sensor readings to room conditions

Two ESP32-based LilyGO boards collect temperature, relative humidity, pressure, particle concentrations and gas indices every 30 seconds. They upload readings over Wi-Fi to the KIOS IoT platform.

- **Dashboard:** The Python app retrieves recent readings, checks for gaps and invalid values, and uses five-minute averages for the main cards. Open the [study-room view](docs/images/study-room.png) to see how measurements, suggested checks and a forecast appear together.
- **Portable receiver:** The study-room board calculates condition codes locally and sends them alongside the latest temperature, humidity and VOC Index over LoRa. The receiver alternates between the latest readings (left) and messages based on recent averages (right).

![Two screens of the same LoRa receiver showing the latest readings and the corresponding condition messages](docs/images/lora-receiver.jpg)

## Machine learning results

**15-minute forecasts.** Gradient boosting reduced mean absolute error for the volatile organic compound (VOC) Index by **16.43% in the office** and **18.61% in the study room** compared with assuming the latest five-minute average would stay unchanged. The test covered 17,266 forecasts per room (thesis, Table 5.27).

**Room-state estimation.** I tested whether changes in the study room's environmental readings could indicate door position and occupancy. The dashboard shows an experimental door estimate and requires two consecutive predictions before switching between open and closed. Occupancy results varied too much across live sessions to include in the dashboard.

## Try the demo

No sensors, credentials or model training are required. The dashboard runs locally. From the repository root in **Windows PowerShell**:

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

The app starts in **Live KIOS** mode. Missing-credential warnings are expected if you have no keys.

1. Expand **Data & preview settings** below the room list and select **Demo**.
2. Choose a room under **Apply scenario to** and select a **Preview scenario**.
3. Click the room to explore its cards and trends.

Demo readings, condition flags and outlooks are simulated. The demo does not run the live door classifier. The screenshots above show the original live system.

### Optional: live KIOS data

For authorised live access, stop the app and create the following local file once:

```powershell
Copy-Item KIOS_KEYS.example.env KIOS_KEYS.local.env -Confirm
```

Fill in the two blank values in `KIOS_KEYS.local.env` with the corresponding **read-only** keys, then restart the app. Alternatively, set environment variables with the same names. Non-empty environment values take precedence. No Wi-Fi credentials or write keys are required. Never commit or distribute the local file.

Live operation needs a reachable KIOS service and recent data on the original channels (Office 0020 and Study Room 0036). Gaps, sensor restarts and invalid readings can make some assessments unavailable.

## Code and checks

- [Streamlit app](dashboard_mockup/app.py): navigation, cards, charts and data selection.
- [KIOS data](dashboard_mockup/kios_data.py) and [indicator rules](review_dashboard_indicators.py): retrieval, recent history and condition checks.
- [VOC forecasts](dashboard_mockup/voc_forecast.py), [room-state predictions](dashboard_mockup/room_states.py) and [door confirmation](dashboard_mockup/door_display.py).
- [Saved models](models/): selected fitted models and manifests. The manifests describe the original experiments, not an inventory of this distribution.
- [LilyGO firmware](firmware/README.md): sensor acquisition, KIOS uploads, LoRa condition messages and the portable receiver. Building or flashing firmware is not required to run the dashboard.
- [Research code guide](RESEARCH.md): data preparation, training, comparisons and evaluation in Chapters 4 and 5. The dashboard uses saved models. It does not require the original training data or any training commands.

### Optional: automated dashboard tests

These checks do not require live credentials. You can skip them when launching the dashboard.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -p "test_dashboard*.py"
```

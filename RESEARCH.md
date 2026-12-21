# Research code guide

Start with the [dashboard instructions](README.md) to use the finished system. The files below explain how the thesis experiments were performed. They are not additional dashboard setup steps.

## Where to look

The original Python scripts stay at the project root because they import each other and resolve experiment files relative to that location. The existing `dashboard_mockup` folder contains the actual dashboard, including the live inference code.

| Thesis topic | Source files and purpose |
| ---| --- |
| Collection and preparation, §§3.4–3.5 and 4.1–4.2 | [Dated KIOS downloads](download_experiment_data.py), [general archive cleaning](clean_iot_data.py) and [labelled intervals](prepare_experiment_labels.py). These are separate workflows. The general cleaner expects an earlier consolidated CSV, not a dated snapshot directory. |
| Initial classification, §§4.3–4.5, 5.2.1 and 5.3.1 | [Training and scoring](train_experiment_models.py): feature construction, grouped validation by date, majority baseline and classification metrics. |
| Door experiments, §5.2 | [Sensor selection](compare_door_sensor_selection.py), [particle combinations](compare_door_particle_sets.py), [time](compare_door_time_context.py), [background errors and classifiers](compare_door_background_models.py), [blends](compare_door_updated_blend.py) and [pressure](compare_pressure_reassessment.py). |
| Occupancy experiments, §5.3 | [Label sensitivity](compare_occupancy_revisions.py), [history](compare_occupancy_history.py), [PM1 with temperature and humidity](compare_occupancy_joint_thermal.py), [feature representations](compare_occupancy_representations.py), [classifiers](compare_occupancy_classifier_families.py), [background](compare_occupancy_extended_background.py) and [blending](compare_occupancy_equal_blend.py). Occupancy was evaluated but is not displayed in the final dashboard. |
| Live candidates, §§4.4.2 and 5.4 | [Model preparation](prepare_live_room_states.py), [pressure candidates](prepare_live_pressure_models.py), [prediction service](dashboard_mockup/room_states.py), [experimental interface](dashboard_mockup/state_testing_ui.py) and [recording](dashboard_mockup/validation_log.py). The final interface uses [E2 confirmation](dashboard_mockup/door_display.py), not the full experimental comparison screen. |
| Forecasting, §§4.3.4 and 5.5 | [Temperature and VOC comparisons](compare_environment_forecasts.py) and [verification](verify_environment_forecasts.py). The [live outlook](dashboard_mockup/voc_forecast.py) uses the selected VOC models. The five-minute background predictions used for classification are a different experiment. |

## December evaluation

- [13 December](evaluate_room_state_visit.py): reconstructs the visit using archived readings and checks against recorded predictions. It was not a fully live session.
- [Retraining](compare_december_refits.py): compares original models with refits using 17 December observations on the morning of 18 December. The offline score columns ending in `2` refer to this comparison. The saved E2 classifier also used the morning observations, so it was evaluated on the later sessions, not that morning.
- [17–18 December replay](evaluate_december_sessions.py): a **later reconstruction** of the scoring calculations, not a training script or the original recorder. It reads the five original sessions and prints aggregate metrics without changing the recordings.

The replay matches timely predictions to confirmed intervals by source time. It excludes the mistaken morning interval on 18 December and the minute before the late afternoon departure entry. For the evening session it uses the confirmed sequence of intervals and applies the corrected empty-room label from the original action, not the later correction. These adjustments apply only to those specific recordings.

Classification uses all eligible readings. The stability comparison uses the latest reading issued at each dashboard update, without substituting an earlier reading when that latest reading is outside a scored interval. It replays one, two and three confirmations for E, with a 95-second gap breaking a pending change. It reports mean balanced accuracy across sessions and sums switches within sessions. A first matching **issue** after a door change can use an older source reading. The replay flags this separately, since it is not evidence that the sensor detected the change.

## What can be run

The [dashboard and its tests](README.md) run without research archives. To include the additional software checks, run this from the repository root in the same environment:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -p "test_*.py"
```

These tests check code behaviour, not the reported model accuracies. The research scripts are supplied for inspection. Original readings, labels, observation logs and intermediate experiment outputs are not distributed. Read keys do not recreate those records. Several scripts expect specific historical snapshots and checksums, and some require new output directories. Do not remove the supplied models to rerun an experiment.

With authorised access to the original five session folders, pass their parent directory to `evaluate_december_sessions.py`. Each session requires its original `observations.jsonl` and `predictions.jsonl`. No KIOS connection or model fitting is involved in this replay.

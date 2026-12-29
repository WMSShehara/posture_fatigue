# Desk posture and trapezius fatigue: code and how to use it

## What changed from your old code

| Old file | New file | Main fixes |
| --- | --- | --- |
| ESP32 sketch | `esp32_imu/esp32_imu.ino` | USB cable (Plux keeps Bluetooth), fixed 100 Hz timer, `seq` counter for loss, LED/LCD feedback that is OFF by default |
| `imu_logger.py` | `imu_logger.py` | Reads 8 values incl. `seq`; you type block markers while recording; shows rate and loss live |
| `merge_sync.py` | `merge_sync.py` | Correct clocks (old one crashed); reads OpenSignals header; time from `nSeq`; finds the 3-shrug pattern at start AND end; EMG stays at 1000 Hz |
| none | `calibration.py` | MVC per channel and neutral angle per person |
| `features.py` | `features.py` | EMG features from 1000 Hz signal, %MVC, MDF on unrectified signal, EMG gaps, angle relative to neutral, arm-hold fatigue slopes, quality checks, quick-look plots |
| `train_model.py` | `train_model.py` | Posture model with baselines; fatigue model with per-person standardisation; confusion matrices; ESP32 threshold |
| none | `results.py`, `link_test.py` | Hypothesis tables and plots; wireless loss / rate / jitter |
| none | `make_demo_data.py` | Simulated recordings to test everything before you have real data |

`common.py` holds all settings (sensor orientation, filter bands, window length).

## 1. Install (once)

```
pip install -r requirements.txt
```

Put all files in one folder, e.g. `fatigue_project/`, and open it in VS Code.
Run every command from that folder.

## 2. Test the pipeline today with simulated data

```
python make_demo_data.py
python merge_sync.py --all
python calibration.py --all
python features.py --all
python results.py
python train_model.py
python link_test.py
```

Look at `data/features/quicklook_D01_S1.png` and the files in `data/results/`.
The demo results are perfect because the data is simulated: they only prove
the code works. Delete `data/` before real recordings.

## 3. ESP32 (Arduino IDE)

1. Board: "ESP32 Dev Module" (any ESP32 works; `USE_BT` stays 0).
2. Wiring: MPU6050 VCC 3V3, GND, SDA GPIO21, SCL GPIO22. LED on GPIO2.
   I2C LCD: set `USE_LCD 1` and install the *LiquidCrystal_I2C* library.
3. Upload, then open Serial Monitor (115200): lines like
   `152,1530,0.9981,0.0123,0.0411,0.122,-0.305,0.061`. **Close Serial Monitor**
   (only one program can use the COM port).
4. Put the port from Arduino IDE (Tools > Port) in `PORT` in `imu_logger.py`,
   or pass it: `python imu_logger.py P01_S1 COM7`.
5. The USB cable powers the ESP32 and carries the data. Use a 2-3 m cable,
   run it over the shoulder or along the chair back, and tape it to the
   clothing so head and arm movements do not pull on the sensor.
6. Orientation check: mount the MPU6050 on the upper back, x axis pointing up.
   Run the pilot, then look at the quick-look: bending forward must give a
   **positive** angle. If negative, set `FLEX_SIGN = -1` in `common.py`
   **and** `#define FLEX_SIGN -1` in the sketch.

Feedback (LED/LCD warnings) starts OFF. Keep it OFF during data collection,
or the warnings change the posture you are measuring. Type `f` in the logger
to switch it on for the demo.

## 4. Recording a session

1. OpenSignals: CH1 and CH2 visible, 1000 Hz. Start recording.
2. Terminal: `python imu_logger.py P01_S1`
3. Type markers (letter + Enter) at the **start** of each block:

| Key | Block |
| --- | --- |
| `y` | just before the sync gesture (start and end) |
| `r` | rest |
| `a` | arm-hold test |
| `t` | typing task |
| `u` / `s` | upright / slouched typing (S1 only) |
| `n` | neutral posture (calibration) |
| `m` | each MVC trial (calibration) |
| `x` | end of the last block |

   Session order: `y` + 3 shrugs, `r`, `a`, `r`, `t`, (S1: `r`, `u`, `r`, `s`), `x`, `y` + 3 shrugs.
   Calibration (`P01_CAL`): `y` + shrugs, `n`, `m`, `r`, `m`, `r`, `m`, `x`, `y` + shrugs.
4. Stop the logger (Ctrl+C), then stop OpenSignals.
5. Export/rename the OpenSignals file as **`data/raw/emg_P01_S1.txt`**
   (tab-separated .txt). The logger already saved `data/raw/imu_P01_S1_<date>.csv`.

Markers are optional (without them `features.py` uses the default protocol
timing), but with them the blocks are exact. Use the same tags everywhere:
`P01_CAL`, `P01_S1`, `P01_S2`, `P01_S3`, `P01_CAL_END`.

## 5. Right after each session (quality check, 1 minute)

```
python merge_sync.py P01_S1
python features.py P01_S1        # needs P01_calib.json, so do calibration.py P01 first
```

- `merge_sync.py` must say **OK** (start and end gestures agree within 20 ms).
- `features.py` must say **PASS**. If FAIL, it names the check
  (sync, loss, rest EMG too high, IMU moved, weak MVC). Fix and repeat the session.
- Open `data/features/quicklook_P01_S1.png`: blocks in the right places,
  EMG burst in the arm-hold, angle jumps in the slouched block.

## 6. After all sessions

```
python calibration.py --all
python features.py --all
python results.py
python train_model.py
```

- `results.py` -> H1 (arm-hold RMS up, median frequency down from S1 to S3),
  H2 (upright vs slouched, flexion vs %MVC). Add Borg ratings in
  `data/results/borg.csv` (columns `person,session,borg`).
- `train_model.py` -> leave-one-person-out accuracy, confusion matrices,
  and a `#define FLEX_WARN_DEG` line to paste into the ESP32 sketch.

## 7. Wireless link tests (Plux EMG)

Name recordings `LINK_T1_r1` ... `LINK_T7_r3` (test, repeat): OpenSignals file
`data/raw/emg_LINK_T3_r2.txt`, logger `python imu_logger.py LINK_T3_r2`.
2 minutes each. Then `python link_test.py`.

Only the Plux hub moves: carry it to each distance and orientation while the
PC stays put. The IMU can stay on the desk on its cable; its numbers serve
as the wired reference (it should show no loss in every condition).
Bluetooth Classic resends lost packets, so at long range you usually see
**more delay and jitter first** and sample loss only when the link really
breaks. Report both, and compare with the wired IMU.

## Notes

- The sync offset has a constant bias of roughly 50-100 ms, because the EMG
  burst starts slightly before the shoulder moves. It is the same in every
  session and does not matter for 30 s windows.
- If OpenSignals' header has other column names (e.g. your own labels),
  check `emg_channels` in `data/processed/<TAG>_sync.json`.
- If the 3 shrugs are not found, the scripts stop with a message. Shrugs
  must be sharp, 1 s apart, with full relaxation between them.

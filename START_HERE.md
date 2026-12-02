# Automated Dry Start | Independent bench
## What you can demonstrate
One Linux laptop runs ROS 2 Humble, a source, HMI and virtual receiver. ROS discovery and all bench traffic stay on localhost, domain 73. The bench service requests a verification; the vision application decides; the receiver consumes a fresh grant once. There is no vehicle connection. English slides and this guide are for the presentation. Historical application controls and project files retain their original names. Run the commands below from the folder containing bench.sh in each terminal.

## Monday, November 30 | Build and rehearse (Daniel, proposed)
Use the team's working Ubuntu 22.04 / Humble installation and system Python for ROS. Confirm /opt/ros/humble/setup.bash exists; from a fresh terminal run:
```bash
bash bench.sh build
bash bench.sh check
```
Check starts and stops its own synthetic run. Keep the JSON verification report in evidencia/. If build fails, save its output and review instalacion/LEEME_PRIMERO.md. Do not start duplicate ADS nodes. In terminal A start the integrated demo. In B record the topics before any trial. In C start an attempt, watch for the grant and expiry, then stop. In D watch the receiver log.
```bash
# A
bash bench.sh demo
# B
bash bench.sh record
# C
bash bench.sh start
# After observing the grant and its expiration
bash bench.sh stop
bash bench.sh scenario denied
bash bench.sh start
# D
bash bench.sh audit
```
Open http://127.0.0.1:8080/. Read the attempt ID, source label and HMI status. Three cycles per scenario for valid, denied, expired and repeated events are the proposed 12 controlled sequences. The manual source repeats its decision every 0.2 s. For a fresh grant look for one acceptance; for replay observe the repeated ID with already_consumed; for expiry wait past valid_until before stopping; for denial use the denied scenario. For a deliberate expired-before-first-receipt case use the automatic check fixture and its expired_or_future record. Record the cases actually exercised and their IDs. Technical checks: 12/12 expected behaviors and zero duplicate consumptions. Use Ctrl+C on recording first so the bag closes, then stop the demo before switching source.

## Tuesday, December 1 | Physical preflight (Emiliano and Erick, proposed)
Confirm access to L515, data-capable USB cable, mount, test participants, accessories and existing enrollment templates. Use the team's working camera Python environment, separate from ROS. The base ZIP contains the application, model manifest and packages, but does not contain biometric enrollment or the two ONNX weights. The application loads the models or downloads and verifies them on first use. Copy the verified model files from the working installation if offline; register or import templates with the tested enrollment workflow. Keep the bank and thresholds fixed throughout the study.
```bash
# Vision environment, Ubuntu native preferred when the L515 works there
python scripts/probe_camera.py --kind l515 --frames 90 --out evidence/camera_probe.json
python drive_start.py
```
The probe releases the camera before the application opens it. Open http://127.0.0.1:8000/ and select the physical L515. Check color and measured depth and that analysis is ready. Record camera/firmware, mode, distance, light, package versions and enrollment date. Stop the simulated server before starting the live bench.
```bash
# Fresh ROS terminal A; keep vision running
bash bench.sh real "$PWD/runtime/bridge_token.txt"
# B and D as before
bash bench.sh record
bash bench.sh audit
# C: one real attempt; close session after the outcome
bash bench.sh start
bash bench.sh stop
```
Real source on Windows + ROS in WSL: retain the already working Windows L515 environment. Check from Ubuntu that the local web controller is reachable at 127.0.0.1:8000 and pass its actual token-file path under /mnt/c/ to bench.sh real. If loopback fails, use the project's documented interop path in CIERRE_ADS.md. That alternative starts the bridge/HMI; launch the receiver separately with the same domain, source the install overlay and use ros2 run ads_ros virtual_receiver. Use domain 73 and ROS_LOCALHOST_ONLY=1 in every manually started ROS terminal. Avoid running the interop bridge and the standard bridge at the same time.
In a separate terminal on the vision host, run `python record_source.py --out evidence/source_session1.csv` before requesting any physical attempt. Choose a new filename for each recording. This observes the local API independently of ROS and preserves source and attempt IDs without saving faces or tokens. Stop with Ctrl+C after recording.

Before booking the full Wednesday run, demonstrate a live registered grant and live rejection. Match source_instance and attempt_id at the application/API, ROS decision and receiver. Save timestamps. A false simulated flag alone also occurs with a substituted camera, so preserve the physical probe, mode and one capture of the setup. If only a webcam is available, complete the RGB/interface rehearsal and reschedule physical depth trials.

## Wednesday, December 2 | Run and close (team, proposed)
09:00–09:30 inspect mount and depth, freeze thresholds, measure illumination/distance, record an identifiable session. 09:30–10:45 run session 1. 11:00–12:15 run session 2, including both light conditions. 12:15–13:00 audit decisions. 14:00–15:00 export plots and insert only traceable results. Keep synthetic checks in separate bags. If camera setup slips, prioritize 30 baseline and 30 negative trials, then report actual completed accessory counts.
Use trial_sheet.csv as the randomized run order. Each of three enrolled people supplies five baseline attempts per light, plus one per accessory and light. Record glasses, cap, mask, wig and beard details. Specify natural or removable beard. For natural facial hair document which comparisons were possible. Negatives comprise 10 external, 10 printed-photo and 10 replay attempts. Log all acquisition failures as rejections, including timeouts. Record missing IDs as missing traces. Do not substitute successful retries for failed attempts.
For each row, enter the binary grant (1/0), measured local_seconds, environment, blocking reason and actual source/attempt IDs. joined=1 requires matching local record, ROS decision and receiver audit. physical_depth_confirmed=1 requires independently confirmed live L515 acquisition for that trial/session; for photos/screens a failed face-depth gate can be the intended outcome. consumptions is the number of accepted receiver events for that unique source/attempt pair. Save the filled sheet as completed.csv.
```bash
python3 review_trials.py completed.csv
```
Baseline target: at least 29/30 grants within two seconds; negative target: zero of 30 granted. Require matching IDs and correct one-shot consumption on all physically attempted trials (90/90 if the design is complete). Report each accessory's permits/attempts, reasons and exact 95% intervals, grouped by participant and lighting. With only six planned observations per accessory these are exploratory. The app timing and broker transport use different endpoints; record both separately with comparable clocks.
To close: save the CSV, rosbag, camera probe, software revision, test manifest, HMI screenshot, and a brief video showing grant and rejection. Photograph camera position and measured seat-to-camera distance. Use pseudonymous subject labels. Include actual attempts and failures, dates and conditions in the paper. Decide whether results support a laboratory TRL 4 proposal. If the chain was not demonstrated, retain integrated TRL 3 and identify the failing link. A physical vehicle transition is a later integration milestone.

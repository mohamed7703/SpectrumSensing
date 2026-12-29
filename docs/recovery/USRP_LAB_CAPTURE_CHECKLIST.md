# USRP lab capture checklist for 14 December 2026

Collect a matched-input receiver baseline and paired over-the-air recordings with the 2.4 GHz antenna. Use the lab transmitter as the target for the paired test. Keep the planned capture on its original setup if the target operates outside the antenna’s rated band.

## 1. Set up the USRP

- [ ] Create a session folder, for example `data/raw/2026-12-14_lab01/`. Save the raw files, `capture_log.csv`, and the `.grc` flowgraph together. Use a local disk with room for `8 × sample rate × seconds` bytes per single-channel file. At 2 MS/s, a 5-second file is 80 MB.
- [ ] In a terminal with UHD available, run `uhd_find_devices`, then `uhd_usrp_probe`. Record the USRP model and serial, receive channel, supported receive ports, and available tuning range. If more than one device appears, select the intended serial in GNU Radio. [Ettus USRP verification guide](https://kb.ettus.com/Verifying_the_Operation_of_the_USRP_Using_UHD_and_GNU_Radio)
- [ ] Check that the antenna and cable fit the selected RX port and that both the antenna and USRP front end cover the target frequency. Match the GNU Radio **Antenna** setting to the physical port on the selected channel. `RX2` is an example, subject to the hardware and connector label. Keep the USRP in receive mode for this setup.

## 2. Build the GNU Radio Companion flowgraph

For GNU Radio Companion 3.10, open [the configured USRP flowgraph](usrp_24ghz_capture.grc). Its pilot defaults are 2437 MHz, 2 MS/s, 10 dB fixed gain, RX2, and five seconds of raw I/Q per file. Confirm the frequency and port before running. Set `output_dir` to your existing session folder and set `capture_label` before each run, for example `p01_ota_target_off` or `p01_ota_target_on`. Each run gets its own timestamped filename. The monitor stays open after the file reaches its sample limit. Stop the flowgraph normally before checking the file.

```text
UHD: USRP Source (Complex)
  ├── File Sink (Complex)
  └── QT GUI Frequency Sink (Complex)
```

- [ ] In **Options**, choose **QT GUI**. Add variables `center_freq`, `samp_rate`, and `rx_gain`. In **UHD: USRP Source**, set one receive channel, **Output Type** to **Complex**, and channel 0 center frequency, gain, and antenna to the planned values. Leave **Device Address** blank if the intended USRP is the only discovered device. Otherwise, use a UHD device argument such as `serial=YOUR_SERIAL`. Use manual gain and disable AGC if the block exposes that setting. [GNU Radio USRP Source settings](https://wiki.gnuradio.org/index.php/USRP_Source)
- [ ] Set `center_freq` from the lab transmitter. Start with `samp_rate = 2e6` for a short narrowband or file-write pilot if the USRP supports it. For a full-waveform recording, use a supported rate with enough usable bandwidth to cover the target, including some margin. A 2 MS/s pilot records only a slice of a 20 MHz Wi-Fi channel. Confirm the actual rate and tune settings when available and log any difference from the requested values. [GNU Radio UHD interface](https://www.gnuradio.org/doc/doxygen/page_uhd.html)
- [ ] Set the **QT GUI Frequency Sink** bandwidth to the sample rate and center frequency to the tuned frequency. Start with low receive gain and test with the target active. If needed, raise gain during the pilot, then keep it fixed for the baseline and all matched runs. If you change gain or another capture setting after a run, record a fresh pair at the new settings.
- [ ] In **File Sink**, select **Complex** and **Overwrite** and keep buffered output enabled. Before every run, enter a fresh absolute output path ending in `.cf32` and confirm the file does not already exist. Wire the File Sink directly to the USRP Source so the saved I/Q retains its amplitude and sample rate. The file contains interleaved `float32` I and Q values, 8 bytes per complex sample, with no metadata header. Record `cf32_le` on a little-endian capture machine. [GNU Radio File Sink](https://wiki.gnuradio.org/index.php?title=File_Sink)
- [ ] Save a short `pilot` file and stop the flowgraph normally. Reopen it with **File Source (Complex) → Throttle (Complex, recorded rate) → QT GUI Frequency Sink**. Check that the file opens and its spectrum looks as expected. Branch from Throttle to a **QT GUI Time Sink (Complex)** and inspect I and Q for flat-topped peaks. Check the acquisition console for UHD overflows or dropped samples. Use Throttle in file playback, where the USRP is absent. [GNU Radio File Source](https://wiki.gnuradio.org/index.php/File_Source)

For exact file lengths, use a separate **No GUI** recording flowgraph with **Run until completion** and a single path `USRP Source → Head (Complex) → File Sink`. Set the Head count to `int(actual_sample_rate * seconds)`. Keep the live flowgraph for preview and manual start/stop. [GNU Radio Head block](https://wiki.gnuradio.org/index.php/Head)

## 3. Collect and label the recordings

Record about 5 seconds per take for the pilot session. Make at least three separate off/on pairs if time allows. Keep the center frequency, sample rate, bandwidth setting, gain, cable, and antenna position fixed across the antenna pairs. Put the transmitter in the intended state before starting each file and hold it there until after the recording stops.

| Done | What to record | Filename suffix | Label |
|---|---|---|---|
| [ ] | USRP RX input fitted with a suitable 50 Ω terminator, if available | `_p00_rx_terminated.cf32` | Receiver baseline. Keep this as a separate control. |
| [ ] | 2.4 GHz antenna connected, lab transmitter off | `_p01_ota_target_off.cf32` | `H0` for detection of the lab target. Ambient RF may be present. |
| [ ] | Same antenna setup, lab transmitter producing the known waveform | `_p01_ota_target_on.cf32` | `H1` only where the target is known to be transmitting. |
| [ ] | Repeat the antenna off/on pair with fresh files | `_p02_...`, `_p03_...` | Increment the pair ID and log each take separately. |

If the source sends bursts, `target_on` describes the run condition. Use trustworthy timing aligned to the capture to mark individual active intervals. If timing is unavailable, keep the run label and leave individual windows unlabeled. If the evaluation question is whether **any** in-band signal is present, the `target_off` file has unknown occupancy until independently annotated.

## 4. Save, log, and verify before leaving

- [ ] Use unique filenames, for example `2026-12-14_lab01_r003_p01_ota_target_off.cf32`. Use the same `pair_id` for the paired off/on files and a different `run_id` for every file, including retries.
- [ ] Enter one row per file in `capture_log.csv`. Use ISO 8601 start and stop times with an explicit time-zone offset. In `rx_setup`, include the antenna or terminator, cable, and for over-the-air runs the antenna position and distance to the transmitter. In `tx_settings`, include the transmitter ID, frequency, waveform, and power setting if known. Record timing references, UHD errors, and any setup changes in the log.

```csv
filename,session_id,run_id,pair_id,condition,start_time,stop_time,usrp_model,usrp_serial,rx_channel,rx_port,rx_setup,center_freq_hz,sample_rate_sps,rx_bandwidth_hz,rx_gain_db,iq_format,tx_settings,tx_timing_reference,file_bytes,sample_count,quality,notes
```

- [ ] Confirm that each file has a nonzero size divisible by 8. Compute `sample_count = file_bytes / 8` and `duration_s = sample_count / actual_sample_rate`. For Head-limited recordings, check that the count matches the setting and check UHD messages separately for gaps.
- [ ] Reopen at least one recording from each condition. Check that the target is visible in the active run and that there are no overload or streaming errors. Mark suspect files in the log and repeat them with new run IDs if possible. Keep the originals together with the log and flowgraph, and back up the session folder before processing the data.
- [ ] For later evaluation, keep each run and its matched off/on pair together when assigning data to training, calibration, or test. Use a separately recorded session for a stronger held-out test when available.

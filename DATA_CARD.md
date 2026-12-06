# AutoBus-12V: Real-World 12V Automotive DC Bus & IoT Sensor Fault Benchmark (144k Windows)

**Publisher:** AutoBus Data  
**Version:** 1.0.0  
**Format:** Modular Apache Parquet (`ZSTD-19`) & UTF-8 CSV  
**Total Windows:** 144,000 (`4.0 s` windows, `0.10 s` sliding stride) across 18,858 reconstructed electrical trajectory episodes (+ 1,080 isolated packet-dropout events)  
**Full 144k Commercial Release (`$39` Personal / `$179` Team / `$499` Enterprise — Instant VAT Invoice + 14-Day Schema-Fit Guarantee):** https://651shadow.gumroad.com/l/autobus-12v?utm_source=datacard  
**1-Page B2B Procurement Datasheet (PDF):** https://github.com/651Shadow/autobus-12v-benchmark/blob/main/docs/AutoBus-12V_B2B_Datasheet.pdf  
**Sliding-Window Leakage Auditor CLI:** https://github.com/651Shadow/autobus-12v-benchmark/blob/main/scripts/check_window_leakage.py

---

## 1. Dataset Summary

**AutoBus-12V** is an authentic, hardware-quantized multivariate electrical & thermal telemetry benchmark captured on a live 12V automotive electrical distribution bus of a 1.6L 4-cylinder ICE passenger sedan. Unlike synthetic Gaussian anomaly benchmarks, it preserves genuine microcontroller ADC quantization, I2C bus register spikes, Hall-effect rail clipping, thermistor spikes, and wireless/serial packet dropouts alongside clean charging and transient load-sag episodes.

---

## 2. Modular Release Files & One-Line Views

Instead of shipping redundant duplicate tables, the master `144,000 × 41` table embeds pre-computed boolean filter columns (`has_sensor_fault`, `is_deoverlapped_anchor`) so you get every benchmark view in one fast download:

| Archive / View | Rows | NaNs | How to Access |
| :--- | ---: | ---: | :--- |
| `autobus_12v_parquet_v1.0.zip` | 144,000 | 26 cols on 1,080 dropout rows | Fast ZSTD-19 Parquet + `quickstart.py` (run `--materialize-all` to emit standalone clean/deoverlapped Parquet & CSV files) |
| `autobus_12v_csv_v1.0.zip` | 144,000 | 26 cols on 1,080 dropout rows | UTF-8 CSV mirror for Excel, R, SQL, and non-Parquet pipelines |
| Clean Baseline slice | 134,589 | 0 | `df[df["has_sensor_fault"] == 0]` |
| Deoverlapped slice | 18,858 | 0 | `df[df["is_deoverlapped_anchor"] == 1]` |
| `autobus_12v_sample_1000.zip` | 1,000 | 26 cols on 12 dropout rows | Evaluation preview from `test` split (935 clean + 65 labeled faults) |

---

## 3. Hardware Instrumentation & Physical Transfer Laws

Telemetry was acquired via an embedded node (`ESP32` 12-bit `3.3 V` ADC, `INA219` high-side voltage/shunt monitor, dual `ACS712-30A` Hall-effect branch current sensors, and an under-hood analog thermal channel) over `4.0 s` intra-window buffers (`N <= 100` samples, `0.10 s` stride, ~4.0 hours total capture):

- **Bus Voltage (`INA219`):** `4 mV` (`0.004 V`) LSB quantization across `v_bus_min_v` and `v_bus_max_v`. Normal bus range `9.258 V – 14.376 V` (`mean 13.62 V`).
- **Primary Branch Current (`ESP32` 12-bit ADC + `ACS712-30A`):** Linear calibration law `I (A) = 0.0183150179 * ADC - 37.8787869167` (`V_ref = 3.3 V`, `4095` counts, `1.5x` divider gain, `66 mV/A` sensitivity).
- **Current Slew Rate (`didt_peak_a_per_s`):** Quantized at `0.091575 A/s` (`0.018315 A/LSB / 0.200 s`).
- **Apparent Load Impedance (`load_impedance_median_ohm`):** Gross bus impedance `V_bus / I_branch1` (not isolated terminal contact resistance).

---

## 4. Ground-Truth Hardware Sensor Fault Modes (`6.5%` / 9,411 Windows)

| Flag Column | Active Rows | Hardware Signature |
| :--- | ---: | :--- |
| `is_packet_dropout` | 1,080 | Full telemetry packet loss (`NaN` telemetry channels; raw sentinel `999` removed) |
| `is_i2c_ov_spike` | 1,670 | `INA219` `0xFFFF` I2C read spike (`v_bus_max_v >= 32.76 V`, exact `32.764 V`) |
| `is_i2c_uv_zero` | 1,843 | `INA219` `0x0000` zero-voltage glitch / brownout (`v_bus_min_v == 0.0 V`) |
| `is_adc_clipped` | 3,470 | `ESP32` 12-bit ADC saturation at `4095` counts (`branch1_current_max_a >= 37.12 A`) |
| `is_temp_spike` | 1,518 | Under-hood analog thermal spike (`temp_max_c >= 86.72 degC`) |
| `has_sensor_fault` | 9,411 | Logical OR of all 5 hardware fault indicators above |

---

## 5. Zero-Leakage Partitioning (`split`)

Consecutive `0.10 s`-stride sliding windows overlap by `97.5%`. To prevent train/test leakage, all windows sharing an extreme-value trajectory signature `(v_bus_min_v, v_bus_max_v, branch1_current_max_a, didt_peak_a_per_s)` are grouped into chronological `episode_id`s (`EP_00001`..`EP_18858`) and partitioned **strictly by `episode_id`** (`80%` `train`, `10%` `val`, `10%` `test`, stratified across clean, fault, and dropout episodes).

---

## 6. Schema Reference (41 Columns)

| Column | Type | Unit | Description |
| :--- | :--- | :--- | :--- |
| `window_id` | `string` | - | Deterministic window identifier W000001..W144000 sorted by episode_id and step_in_episode. |
| `episode_id` | `string` | - | Reconstructed continuous trajectory segment ID (EP_00001..EP_18858 valid, EP_18859..EP_19938 isolated packet dropouts). |
| `step_in_episode` | `int32` | step | 0-based chronological step index within each reconstructed episode (~0.10 s sliding-window stride). |
| `split` | `string` | - | Zero-leakage episode-grouped partition: train (80%), val (10%), or test (10%). |
| `v_bus_mean_v` | `float64` | V | Window mean 12V DC bus voltage measured by INA219 high-side sensor (4 mV LSB). |
| `v_bus_std_v` | `float64` | V | Window standard deviation of 12V DC bus voltage. |
| `v_bus_min_v` | `float64` | V | Window minimum 12V DC bus voltage (0.0 V indicates I2C zero-read brownout/glitch). |
| `v_bus_max_v` | `float64` | V | Window maximum 12V DC bus voltage (32.764 V indicates INA219 0xFFFF register spike). |
| `shunt_current_mean_ma` | `float64` | mA | Window mean auxiliary shunt current from INA219. |
| `shunt_current_std_ma` | `float64` | mA | Window standard deviation of auxiliary shunt current. |
| `branch1_current_mean_a` | `float64` | A | Window mean primary branch current from ACS712-30A Hall sensor via ESP32 12-bit ADC. |
| `branch1_current_std_a` | `float64` | A | Window standard deviation of primary branch current. |
| `branch1_current_max_a` | `float64` | A | Window maximum primary branch current (37.1212 A corresponds to ADC=4095 rail clip). |
| `branch1_current_rms_a` | `float64` | A | Window RMS primary branch current. |
| `branch1_current_median_a` | `float64` | A | Window median primary branch current. |
| `branch1_current_mad_a` | `float64` | A | Window median absolute deviation (MAD) of primary branch current. |
| `branch1_outlier_frac` | `float64` | ratio | Fraction of intra-window samples flagged as statistical outliers on branch 1. |
| `branch1_sat_frac` | `float64` | ratio | Fraction of intra-window samples saturated on branch 1. |
| `branch1_adc_mean` | `float64` | counts | Mean raw 12-bit ESP32 ADC count (0..4095) for branch 1 (I = 0.0183150179 * ADC - 37.8787869167). |
| `branch2_current_mean_a` | `float64` | A | Window mean secondary branch current from second ACS712-30A Hall sensor. |
| `branch2_current_std_a` | `float64` | A | Window standard deviation of secondary branch current. |
| `branch_current_ratio` | `float64` | ratio | Ratio of secondary to primary branch mean current (branch2_current_mean_a / branch1_current_mean_a). |
| `temp_mean_c` | `float64` | degC | Window mean under-hood analog thermal sensor temperature. |
| `temp_max_c` | `float64` | degC | Window maximum under-hood thermal sensor temperature (86.7293 degC indicates sensor clamp/spike). |
| `temp_slope_c_per_s` | `float64` | degC/s | Linear thermal rate of change within the 4.0 s window. |
| `didt_peak_a_per_s` | `float64` | A/s | Peak intra-window current slew rate (di/dt), quantized at 0.091575 A/s. |
| `didt_std_a_per_s` | `float64` | A/s | Standard deviation of intra-window current slew rate (di/dt). |
| `load_impedance_median_ohm` | `float64` | ohm | Median apparent bus load impedance (V_bus / I_branch1); NaN on packet_dropout rows. |
| `sample_dropout_frac` | `float64` | ratio | Fraction of dropped intra-window samples within the 4.0 s buffer. |
| `shunt_power_mean_w` | `float64` | W | Mean auxiliary shunt electrical power (V_bus * I_shunt) computed intra-window. |
| `v_sag_depth_v` | `float64` | V | Transient voltage sag depth: v_bus_mean_v - v_bus_min_v. |
| `v_ripple_span_v` | `float64` | V | Peak-to-peak intra-window voltage span: v_bus_max_v - v_bus_min_v. |
| `branch1_crest_factor` | `float64` | ratio | Branch 1 current crest factor: branch1_current_max_a / branch1_current_rms_a. |
| `bus_regime` | `string` | - | Operating regime: regulated_alternator_charge, battery_or_marginal_charge, heavy_load_sag, sensor_voltage_glitch, or packet_dropout. |
| `is_packet_dropout` | `int8` | 0/1 | 1 when full telemetry window packet failed (all 26 telemetry channels NaN; 1,080 rows). |
| `is_i2c_ov_spike` | `int8` | 0/1 | 1 when INA219 recorded a 0xFFFF register spike (v_bus_max_v >= 32.76 V; 1,670 rows). |
| `is_i2c_uv_zero` | `int8` | 0/1 | 1 when INA219 recorded a zero-voltage glitch/brownout (v_bus_min_v == 0.0 V; 1,843 rows). |
| `is_adc_clipped` | `int8` | 0/1 | 1 when ESP32 12-bit ADC hit 4095 ceiling (branch1_current_max_a >= 37.12 A; 3,470 rows). |
| `is_temp_spike` | `int8` | 0/1 | 1 when thermal channel hit clamp/spike ceiling (temp_max_c >= 86.72 degC; 1,518 rows). |
| `has_sensor_fault` | `int8` | 0/1 | 1 if any of the 5 hardware fault/glitch flags is active (9,411 rows); 0 for pure glitch-free rows (134,589 rows). |
| `is_deoverlapped_anchor` | `int8` | 0/1 | 1 on the midpoint snapshot of each valid continuous episode (18,858 rows) to filter out sliding-window overlap. |

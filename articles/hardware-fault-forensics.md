---
title: What Actually Breaks on a Live 12V Automotive Bus (ESP32 + INA219 + ACS712 Forensics)
tags: esp32, tinyml, iot, datasets
---

# What Actually Breaks on a Live 12V Automotive Bus (ESP32 + INA219 + ACS712 Forensics)

![AutoBus-12V Hardware Fault Forensics and Leakage Comparison](https://raw.githubusercontent.com/651Shadow/autobus-12v-benchmark/main/assets/leakage_and_faults_chart.png)

If you train an edge anomaly detector on clean sine waves with synthetic Gaussian noise sprinkled on top, it usually looks great on a laptop and then falls apart the first week it rides under a car hood.

Real microcontroller hardware does not fail like a bell curve. It fails at discrete register boundaries: I2C NACKs returning `0xFFFF`, zero reads returning `0x0000`, 12-bit ADCs slamming flat against `4095`, analog thermal channels hitting clamp ceilings, and wireless frames dropping out completely.

To get a realistic testbed for firmware filters and lightweight ML models, I logged ~4 hours of live 12V DC electrical bus telemetry from a 1.6L 4-cylinder gas passenger sedan and packaged it as **AutoBus-12V** (`144,000` windows x `41` columns, `4.0 s` windows stepped at a `0.10 s` stride), with a free, no-login `1,000`-row evaluation sample on [Hugging Face](https://huggingface.co/datasets/651shadow/autobus-12v-sensor-fault-sample), [Kaggle (`10.0/10` Usability)](https://www.kaggle.com/datasets/shadow651/autobus-12v-automotive-bus-and-sensor-fault-1k), and [GitHub](https://github.com/651Shadow/autobus-12v-benchmark).

## The Hardware Stack

The capture node used standard off-the-shelf prototyping parts that show up in real aftermarket telematics and indie IoT builds:

- **ESP32** reading dual **ACS712-30A** Hall-effect current sensors (`66 mV/A` sensitivity, `1.5x` divider gain) through its 12-bit `3.3 V` ADC
- **INA219** high-side bus voltage and shunt current monitor over I2C (`4 mV` LSB)
- An under-hood **analog thermal channel**

## 5 Deterministic Hardware Faults Sitting Next to Normal Alternator Regulation

Across the `144,000` captured windows, `134,589` (`93.5%`) are glitch-free baseline operation where `v_bus_mean_v` sits cleanly between `9.258 V` and `14.376 V` (mean `13.62 V`), quantized in exact `4 mV` INA219 steps, while legitimate inductive and starter transients still push `didt_peak_a_per_s` up to `307.51 A/s`.

The remaining `9,411` windows (`6.5%`) capture 5 real hardware failure modes:

1. **ESP32 12-bit ADC Rail Clipping (`3,470` windows, `is_adc_clipped`):** Whenever current spikes past the 12-bit ceiling (`ADC = 4095`), `branch1_current_max_a` locks flat at `37.1212 A`.
2. **INA219 `0x0000` Zero-Reads & Brownouts (`1,843` windows, `is_i2c_uv_zero`):** Bus voltage collapses or zero-register I2C reads pull `v_bus_min_v` to `0.0 V`.
3. **INA219 `0xFFFF` I2C Bus Glitches (`1,670` windows, `is_i2c_ov_spike`):** Engine-bay ignition noise and I2C NACKs produce exact `0xFFFF` register reads that scale to `32.764 V` on `v_bus_max_v`.
4. **Analog Thermal Clamp Spikes (`1,518` windows, `is_temp_spike`):** The thermal channel slams to its `86.7293 degC` clamp ceiling.
5. **Full Packet Dropouts (`1,080` windows, `is_packet_dropout`):** Complete frame loss (cleaned from raw `999` sentinel values into proper `NaN`s across all 26 telemetry channels).

## The Hidden Trap: `+7.67` F1 Points of Sliding-Window Leakage

A `4.0 s` buffer stepped every `0.10 s` means neighboring rows overlap by `97.5%`. If you evaluate a fault classifier with a standard random `StratifiedKFold`, near-identical windows land on both sides of the split and inflate your score.

In the [public Kaggle starter notebook](https://www.kaggle.com/code/shadow651/autobus-12v-hardware-fault-eda-baseline), I trained a `HistGradientBoostingClassifier` on secondary statistical features (excluding direct threshold columns like `v_bus_max_v`, `v_bus_min_v`, `branch1_current_max_a`, and `temp_max_c`):

- **Episode-Grouped 5-Fold CV (`GroupKFold` on `episode_id`, leakage-free):** `F1 = 0.8660`, `ROC-AUC = 0.9474`
- **Random Stratified 5-Fold CV (leaky):** `F1 = 0.9427`, `ROC-AUC = 0.9673`

That `+7.67` F1 point jump is pure overlap memorization. To prevent it, AutoBus-12V reconstructs `18,858` chronological continuous episodes (plus `1,080` isolated dropout events), partitions `train` / `val` / `test` (`80/10/10`) strictly by `episode_id`, and includes an `is_deoverlapped_anchor` flag when you want one midpoint row per episode for classical tabular models.

## Try the Free 1,000-Row Sample in One Line

You can query the free `test`-split Parquet sample (`935` clean + `65` labeled faults) directly with DuckDB or Pandas without downloading anything manually:

```bash
duckdb -c "SELECT bus_regime, COUNT(*) AS windows, ROUND(AVG(v_bus_mean_v), 3) AS mean_v FROM 'https://huggingface.co/datasets/651shadow/autobus-12v-sensor-fault-sample/resolve/main/autobus_12v_sample_1000.parquet' GROUP BY bus_regime;"
```

```python
import pandas as pd

df = pd.read_parquet("hf://datasets/651shadow/autobus-12v-sensor-fault-sample/autobus_12v_sample_1000.parquet")
print(df.shape, df["has_sensor_fault"].value_counts().to_dict())
```

## Links

- **Free 1k Sample & Starter Repo (GitHub):** https://github.com/651Shadow/autobus-12v-benchmark
- **Free 1k Sample (Hugging Face):** https://huggingface.co/datasets/651shadow/autobus-12v-sensor-fault-sample
- **Public EDA & Leakage Baseline Notebook (Kaggle, `10.0/10` Usability):** https://www.kaggle.com/code/shadow651/autobus-12v-hardware-fault-eda-baseline
- **Full 144,000-Window Release (Gumroad / Payhip):** https://651shadow.gumroad.com/l/autobus-12v?utm_source=article | https://payhip.com/b/FIOwR

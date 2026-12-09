# AutoBus-12V: Real-World 12V Automotive DC Bus & IoT Sensor Fault Benchmark (1k Preview)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24971218.svg)](https://doi.org/10.5281/zenodo.24971218)

![AutoBus-12V Hardware Fault Benchmark](assets/cover_1280x720.png)

**Publisher:** AutoBus Data | **Adoption:** `200+` sample downloads (`180+` Hugging Face, `20` Kaggle, `6+` Zenodo) | **Kaggle Usability:** `10.0 / 10` | **Interactive Schema.org Portal:** [Datasheet & 41-Col Explorer](https://651shadow.github.io/autobus-12v-benchmark/) | **Field Guides:** [Overlap Leakage](https://651shadow.github.io/autobus-12v-benchmark/sliding-window-data-leakage-groupkfold.html) · [INA219 0xFFFF](https://651shadow.github.io/autobus-12v-benchmark/ina219-0xffff-spike-12v-automotive.html) · [ESP32 ADC Clip](https://651shadow.github.io/autobus-12v-benchmark/esp32-acs712-automotive-current-clipping.html)

This repository hosts the **free 1,000-row `test`-split preview** (`935` clean + `65` labeled hardware sensor faults). Need all **144,000 windows** across `train` / `val` / `test` for real model training or commercial QA?

- **Interactive Benchmark Portal & Direct PDF:** [AutoBus-12V Schema.org Portal](https://651shadow.github.io/autobus-12v-benchmark/) · [Download 1-Page B2B Technical & Procurement Data Sheet (PDF)](https://651shadow.github.io/autobus-12v-benchmark/AutoBus-12V_B2B_Datasheet.pdf) (instant PDF receipt & VAT invoice, one-time license, **14-day schema-fit refund guarantee**)
- **Free Engineering Tool:** [Audit Your Own Sliding-Window Dataset for Leakage in 60s](scripts/check_window_leakage.py) (`python scripts/check_window_leakage.py --demo`)

| Feature | Free 1k Preview (This Repo) | Full 144k Commercial Benchmark |
| :--- | :--- | :--- |
| **Total Windows (`4.0 s`, `0.10 s` stride)** | `1,000` (`test` split only) | **`144,000`** (`train` `115,585` / `val` `13,994` / `test` `14,421`) |
| **Clean Baseline (`has_sensor_fault == 0`)** | `935` rows | **`134,589`** rows (`0` NaNs) |
| **Labeled Hardware Faults (`5` modes)** | `65` rows (`>=10` per mode) | **`9,411`** rows (`3,470` ADC clip, `1,843` UV zero, `1,670` `0xFFFF` spike, `1,518` temp clamp, `1,080` dropout) |
| **Leakage-Free Reconstructed Episodes** | `625` partial episodes | **`18,858`** continuous episodes + `1,080` dropout events (`is_deoverlapped_anchor`) |
| **Formats & Tooling** | Parquet + CSV | ZSTD-19 Parquet + UTF-8 CSV + `quickstart.py` + Commercial License |
| **Get It Here** | Included in sample/ + [Hugging Face](https://huggingface.co/datasets/651shadow/autobus-12v-sensor-fault-sample) | [**Get Full 144k Dataset on Gumroad (`$39` / `$179` / `$499`)**](https://651shadow.gumroad.com/l/autobus-12v?utm_source=github) · **14-day schema-fit refund guarantee** |

*Evaluation sample ZIP also mirrored on [Kaggle (`10.0/10` Usability)](https://www.kaggle.com/datasets/shadow651/autobus-12v-automotive-bus-and-sensor-fault-1k) and [Payhip (`$0`)](https://payhip.com/b/Yex7T).*

---

## Why Episode-Grouped Splits Matter (Verified Baseline Result)

![Hardware Clamp Boundaries and Sliding-Window Leakage](assets/leakage_and_faults_chart.png)

*Full technical write-up: [What Actually Breaks on a Live 12V Automotive Bus](articles/hardware-fault-forensics.md)*

Because `4.0 s` windows stepped at `0.10 s` overlap by `97.5%`, random `train_test_split` severely inflates validation metrics. Running `HistGradientBoostingClassifier` on secondary telemetry features (excluding direct threshold columns) in our [public Kaggle starter notebook](https://www.kaggle.com/code/shadow651/autobus-12v-hardware-fault-eda-baseline):

- **Episode-Grouped 5-Fold CV (`GroupKFold` on `episode_id`, leakage-free):** `F1 = 0.8660`, `ROC-AUC = 0.9474`
- **Random Stratified 5-Fold CV (leaky):** `F1 = 0.9427`, `ROC-AUC = 0.9673` (`+7.67` F1 points of artificial leakage)

Verify this in 60 seconds on the 1k sample or your own CSV/Parquet telemetry using [`scripts/check_window_leakage.py`](scripts/check_window_leakage.py):

```bash
python scripts/check_window_leakage.py --demo
python scripts/check_window_leakage.py --input your_windows.parquet --target fault --group-col episode_id
```

## Hardware Instrumentation Preserved

Logged over ~4.0 hours on a live 12V DC automotive electrical bus using an **ESP32** (12-bit `3.3 V` ADC), **INA219** high-side bus monitor (`4 mV` LSB), dual **ACS712-30A** Hall-effect current sensors (`66 mV/A`, `1.5x` divider gain), and an under-hood analog thermal probe:

- `is_adc_clipped`: ESP32 ADC pegged at `4095` (`branch1_current_max_a = 37.1212 A`)
- `is_i2c_ov_spike`: INA219 `0xFFFF` I2C register glitch (`v_bus_max_v = 32.764 V`)
- `is_i2c_uv_zero`: INA219 `0x0000` zero-read / bus brownout (`v_bus_min_v = 0.0 V`)
- `is_temp_spike`: Analog thermal channel clamp spike (`temp_max_c = 86.7293 degC`)
- `is_packet_dropout`: Full frame loss cleanly normalized from raw `999` sentinels to `NaN`

## Quick Load (Python / DuckDB)

```python
import pandas as pd

df = pd.read_parquet("hf://datasets/651shadow/autobus-12v-sensor-fault-sample/autobus_12v_sample_1000.parquet")
print(df.shape, df["has_sensor_fault"].value_counts().to_dict())
```

```bash
duckdb -c "SELECT bus_regime, COUNT(*) AS windows, ROUND(AVG(v_bus_mean_v), 3) AS mean_v FROM 'https://huggingface.co/datasets/651shadow/autobus-12v-sensor-fault-sample/resolve/main/autobus_12v_sample_1000.parquet' GROUP BY bus_regime;"
```

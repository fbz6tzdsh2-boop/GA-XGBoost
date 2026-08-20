# GA-XGBoost workflow

## Input

Provide an Excel or CSV file containing:

| Column | Meaning |
|---|---|
| `Thickness` | Sheet thickness (mm) |
| `Temperature` | Temperature (°C) |
| `Stress` | Applied stress (MPa); negative = compression, positive = tension |
| `Frequency` | Frequency (Hz) |
| `Flux_Density` | Flux density (T) |
| `Experiment_Scheme` | Experimental-condition category |
| `Loss` | Iron loss (W/kg) |

```bash
python ga_xgboost_public.py --data dataset.xlsx
```

## Stress input

The model uses stress magnitude in `Preprocessor._transform()`:

```python
output["Stress"] = np.abs(df["Stress"].astype(float))
```

To use signed stress, change this line to:

```python
output["Stress"] = df["Stress"].astype(float)
```
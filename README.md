# Water Demand Forecasting

This project forecasts water consumption with an LSTM model and presents the results in a Streamlit dashboard. It is built around a cleaned global water-consumption dataset and supports country-level trend analysis, cross-country comparison, and short-term forecasting.

## What It Does

- Displays historical consumption trends for a selected country.
- Compares multiple countries on the same timeline.
- Generates future consumption forecasts from the trained LSTM model.
- Shows basic statistical analysis, including a correlation matrix and rainfall comparison when the source data includes rainfall values.

## Project Structure

- `data/cleaned_global_water_consumption.csv` - cleaned source dataset.
- `model/train_model.py` - training script for the LSTM model and scaler.
- `model/water_model.h5` - saved model used by the app.
- `model/scaler.pkl` - fitted scaler used during inference.
- `app/app.py` - Streamlit dashboard.

## Requirements

- Python 3.10 or newer.
- Packages listed in `requirements.txt`.

## Setup

From the project root, install dependencies:

```bash
pip install -r requirements.txt
```

If you prefer an isolated environment, create and activate a virtual environment first, then install the same requirements.

## Train The Model

Run the training script from the `model/` directory so its relative paths resolve correctly:

```bash
cd model
python train_model.py
```

Training saves the fitted scaler to `model/scaler.pkl` and writes the model artifact to `model/water_model.keras`.

## Run The Dashboard

Start Streamlit from the `app/` directory:

```bash
cd app
streamlit run app.py
```

The app loads data and model files using relative paths, so launching it from `app/` avoids file-not-found errors.

## Using The Dashboard

1. Select a country from the sidebar.
2. Choose comparison countries if you want to inspect multiple series.
3. Adjust the forecast horizon with the slider.
4. Review the trend, comparison, forecast, and analysis tabs.

## Notes

- The dashboard expects the cleaned dataset and trained model artifacts to be present in the repository.
- If you retrain the model, make sure the dashboard points to the model file you intend to use.
- The rainfall analysis only appears when the source dataset contains the rainfall column.

## Troubleshooting

- If Streamlit cannot find the model or dataset, confirm you launched it from the `app/` directory.
- If you retrain the model and want to use the newly generated `.keras` file, update the app to load that file or export the model in the same format used by the dashboard.
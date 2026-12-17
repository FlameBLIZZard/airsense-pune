"""Fixed settings for the Pune collector."""

from pathlib import Path

# Pune city centre (Shivajinagar). OpenAQ allows a search radius of at most 25 km.
PUNE_LAT = 18.5204
PUNE_LON = 73.8567
RADIUS_M = 25_000
TIMEZONE = "Asia/Kolkata"

# OpenAQ parameter id for PM2.5 (µg/m³).
PM25_PARAMETER_ID = 2

# A station counts as active if it reported within this many days.
ACTIVE_WITHIN_DAYS = 30

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
STATIONS_CSV = DATA_DIR / "stations.csv"
PM25_CSV = DATA_DIR / "pm25_daily.csv"
WEATHER_CSV = DATA_DIR / "weather_daily.csv"
WEATHER_FORECAST_CSV = DATA_DIR / "weather_forecast.csv"
RUNS_CSV = DATA_DIR / "runs.csv"
WEATHER_FC_DAY2_CSV = DATA_DIR / "weather_past_forecast_day2.csv"
FORECASTS_CSV = DATA_DIR / "forecasts.csv"
MODELS_DIR = DATA_DIR.parent / "models"
RESULTS_DIR = DATA_DIR.parent / "results"

WEATHER_DAILY_VARS = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
    "wind_speed_10m_max",
    "wind_direction_10m_dominant",
    "surface_pressure_mean",
    "shortwave_radiation_sum",
]

from datetime import date

import pandas as pd
import pytest

from airsense import __main__ as cli
from airsense import config, store
from airsense.openaq import OpenAQError


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "STATIONS_CSV", tmp_path / "stations.csv")
    monkeypatch.setattr(config, "PM25_CSV", tmp_path / "pm25_daily.csv")
    return tmp_path


class FakeAPI:
    def __init__(self, stations=(), failing=()):
        self._stations = list(stations)
        self._failing = set(failing)

    def pm25_stations(self, *args, **kwargs):
        return self._stations

    def sensor_days(self, sensor_id, start, end):
        if sensor_id in self._failing:
            raise OpenAQError(f"GET /sensors/{sensor_id}/days -> 404")
        return [{"sensor_id": sensor_id, "date": start.isoformat(), "pm25": 40.0}]


def test_one_failing_sensor_is_skipped(data_dir):
    stations = pd.DataFrame({"sensor_id": [1, 2, 3]})
    added = cli._collect_pm25(FakeAPI(failing={2}), stations, date(2026, 12, 20), date(2026, 12, 21))
    assert added == 2
    assert sorted(store.load(config.PM25_CSV)["sensor_id"]) == [1, 3]


def test_all_sensors_failing_still_fails_the_run(data_dir):
    stations = pd.DataFrame({"sensor_id": [1, 2]})
    with pytest.raises(OpenAQError):
        cli._collect_pm25(FakeAPI(failing={1, 2}), stations, date(2026, 12, 20), date(2026, 12, 21))


def test_empty_station_refresh_keeps_previous_list(data_dir):
    pd.DataFrame({"sensor_id": [1, 2]}).to_csv(config.STATIONS_CSV, index=False)
    df = cli._stations(FakeAPI(stations=[]), refresh=True)
    assert list(df["sensor_id"]) == [1, 2]


def test_empty_csv_loads_as_empty_table(tmp_path):
    path = tmp_path / "stations.csv"
    path.write_text("")
    assert store.load(path).empty

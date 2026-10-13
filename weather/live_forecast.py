"""
Multi-day weather prediction for a place: live numerical-weather-prediction
data from Open-Meteo (free, no API key), analysed against this project's own
local climatology and ML model.

Why a live source at all: IMD's gridded rainfall product (data/rainfall/)
lags real time by roughly a year, so weather.forecast_model can only forecast
~2 weeks past its *last data point*, not past today -- for "the next few
days" it would always fall back to a climatological average. Open-Meteo
serves real model-run forecasts (up to 16 days) for temperature, rainfall,
rain probability, humidity, wind and UV, which the local data simply doesn't
contain.

What stays local: every forecast day is compared with this place's own
historical normal for that time of year (models/climatology.csv, built from
the IMD record), giving the "above/below normal" analysis, and the local ML
forecast is attached alongside whenever its horizon reaches the day in
question. If Open-Meteo can't be reached, the last successful response for
that location is reused if it's fresh enough (data/forecast/live_cache/),
otherwise this falls back to the local climatology/ML rainfall-only outlook
and says so -- the app never hard-fails because the internet is down.
"""
import json
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx

BASE_DIR = Path(__file__).parent.parent
CACHE_DIR = BASE_DIR / "data" / "forecast" / "live_cache"

API_URL = "https://api.open-meteo.com/v1/forecast"
MAX_DAYS = 16  # Open-Meteo's forecast range
MEMORY_TTL_S = 30 * 60  # forecasts update a few times a day; 30 min is plenty fresh
STALE_CACHE_MAX_AGE_S = 48 * 3600  # an offline fallback older than this is too stale to call a forecast

DAILY_VARS = [
    "weather_code", "temperature_2m_max", "temperature_2m_min", "apparent_temperature_max",
    "precipitation_sum", "precipitation_probability_max", "relative_humidity_2m_mean",
    "wind_speed_10m_max", "wind_gusts_10m_max", "uv_index_max",
]

# WMO weather interpretation codes, as used by Open-Meteo.
_WMO = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Rime fog",
    51: "Light drizzle", 53: "Drizzle", 55: "Dense drizzle", 56: "Freezing drizzle", 57: "Freezing drizzle",
    61: "Light rain", 63: "Moderate rain", 65: "Heavy rain", 66: "Freezing rain", 67: "Freezing rain",
    71: "Light snow", 73: "Snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Light showers", 81: "Showers", 82: "Violent showers",
    85: "Snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Severe thunderstorm with hail",
}

# IMD's daily rainfall intensity categories (mm/day).
_IMD_CATEGORIES = [
    (0.1, "No rain"), (2.5, "Very light rain"), (15.6, "Light rain"), (64.5, "Moderate rain"),
    (115.6, "Heavy rain"), (204.5, "Very heavy rain"), (float("inf"), "Extremely heavy rain"),
]

_memory_cache = {}  # (lat, lon) -> (fetched_monotonic, payload)


class LiveForecastError(RuntimeError):
    pass


def rain_category(mm):
    for upper, label in _IMD_CATEGORIES:
        if mm < upper:
            return label
    return _IMD_CATEGORIES[-1][1]


def _cache_path(lat, lon):
    return CACHE_DIR / f"{lat:.2f}_{lon:.2f}.json"


def _fetch(lat, lon):
    """Raw Open-Meteo daily payload for (lat, lon): memory cache, then network,
    then a recent-enough disk cache. Returns (payload, source) where source is
    'live' or 'cached'. Raises LiveForecastError if nothing usable exists."""
    key = (round(lat, 2), round(lon, 2))
    hit = _memory_cache.get(key)
    if hit and time.monotonic() - hit[0] < MEMORY_TTL_S:
        return hit[1], "live"

    params = {
        "latitude": key[0], "longitude": key[1], "daily": ",".join(DAILY_VARS),
        "timezone": "Asia/Kolkata", "forecast_days": MAX_DAYS,
    }
    try:
        resp = httpx.get(API_URL, params=params, timeout=httpx.Timeout(8.0))
        resp.raise_for_status()
        payload = resp.json()
        if "daily" not in payload:
            raise LiveForecastError(payload.get("reason", "unexpected response"))
        payload["fetched_at"] = datetime.now().isoformat(timespec="seconds")
    except (httpx.HTTPError, ValueError, LiveForecastError) as e:
        path = _cache_path(*key)
        if path.exists() and time.time() - path.stat().st_mtime < STALE_CACHE_MAX_AGE_S:
            return json.loads(path.read_text()), "cached"
        raise LiveForecastError(f"Couldn't reach the live forecast service ({e}).")

    _memory_cache[key] = (time.monotonic(), payload)
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _cache_path(*key).write_text(json.dumps(payload))
    except OSError:
        pass  # the disk cache is only an offline nicety
    return payload, "live"


def _local_normals(grid_lat, grid_lon):
    """{doy: climatology_mm} for one IMD grid cell, or {} if the model files
    aren't there -- filtered once per request rather than once per day."""
    from weather import forecast_model  # lazy: pulls in lightgbm

    if not forecast_model.model_available():
        return {}
    _, climatology = forecast_model._load()
    cell = climatology[(climatology["latitude"] == grid_lat) & (climatology["longitude"] == grid_lon)]
    return dict(zip(cell["doy"].astype(int), cell["climatology_mm"].astype(float)))


def _doy(d):
    import pandas as pd
    from weather import features as feat

    return int(feat.doy_365(pd.Series([pd.Timestamp(d)]))[0])


def _analyse_day(day, normal_mm):
    rain = day["rain_mm"]
    day["rain_category"] = rain_category(rain)
    if normal_mm is not None:
        day["normal_rain_mm"] = round(normal_mm, 2)
        diff = rain - normal_mm
        if abs(diff) < max(1.0, 0.25 * normal_mm):
            day["vs_normal"] = "near normal"
        else:
            day["vs_normal"] = "above normal" if diff > 0 else "below normal"

    alerts = []
    if rain >= 64.5:
        alerts.append(f"{day['rain_category'].lower()} ({rain} mm)")
    if day.get("rain_chance_pct") is not None and day["rain_chance_pct"] >= 70 and rain >= 15.6:
        alerts.append("high chance of significant rain")
    if day.get("temp_max_c") is not None and day["temp_max_c"] >= 40:
        alerts.append(f"heat ({day['temp_max_c']} °C)")
    if day.get("feels_like_max_c") is not None and day["feels_like_max_c"] >= 45:
        alerts.append(f"heat stress (feels like {day['feels_like_max_c']} °C)")
    if day.get("wind_gust_kmh") is not None and day["wind_gust_kmh"] >= 60:
        alerts.append(f"strong wind gusts ({day['wind_gust_kmh']} km/h)")
    if day.get("weather_code") in (95, 96, 99):
        alerts.append("thunderstorms")
    if day.get("uv_index") is not None and day["uv_index"] >= 11:
        alerts.append("extreme UV")
    day["alerts"] = alerts
    return day


def _summarise(days, place_name):
    rain_total = round(sum(d["rain_mm"] for d in days), 1)
    normal_vals = [d["normal_rain_mm"] for d in days if "normal_rain_mm" in d]
    summary = {
        "days": len(days),
        "total_rain_mm": rain_total,
        "rainy_days": sum(1 for d in days if d["rain_mm"] >= 2.5),
        "wettest_day": max(days, key=lambda d: d["rain_mm"])["date"],
    }
    if len(normal_vals) == len(days):
        normal_total = round(sum(normal_vals), 1)
        summary["normal_total_rain_mm"] = normal_total
        if normal_total > 0:
            summary["rain_vs_normal_pct"] = round(100 * (rain_total - normal_total) / normal_total)

    temps = [d for d in days if d.get("temp_max_c") is not None]
    if temps:
        hottest = max(temps, key=lambda d: d["temp_max_c"])
        coolest = min(temps, key=lambda d: d["temp_min_c"])
        summary["hottest_day"] = {"date": hottest["date"], "temp_max_c": hottest["temp_max_c"]}
        summary["coolest_night"] = {"date": coolest["date"], "temp_min_c": coolest["temp_min_c"]}
        summary["avg_temp_max_c"] = round(sum(d["temp_max_c"] for d in temps) / len(temps), 1)
        first, last = temps[0]["temp_max_c"], temps[-1]["temp_max_c"]
        summary["temperature_trend"] = (
            "warming" if last - first >= 2 else "cooling" if first - last >= 2 else "steady"
        )

    alert_days = [{"date": d["date"], "alerts": d["alerts"]} for d in days if d["alerts"]]
    summary["alerts"] = alert_days

    # A plain-English headline, so every consumer (chat, map, CLI) says the same thing.
    parts = [f"{place_name}: {rain_total} mm of rain expected over {len(days)} day(s), "
             f"{summary['rainy_days']} rainy day(s)"]
    if "rain_vs_normal_pct" in summary:
        pct = summary["rain_vs_normal_pct"]
        parts.append(
            "about normal for this time of year" if abs(pct) < 20
            else f"{abs(pct)}% {'above' if pct > 0 else 'below'} the usual for this time of year"
        )
    if temps:
        parts.append(f"highs around {summary['avg_temp_max_c']} °C ({summary['temperature_trend']})")
    if alert_days:
        parts.append(f"watch out on {', '.join(a['date'] for a in alert_days[:3])}")
    summary["headline"] = "; ".join(parts) + "."
    return summary


def forecast_place(place, days=7, start_date=None):
    """Day-by-day weather prediction plus analysis for an Indian place.

    `days`: 1-16. `start_date`: YYYY-MM-DD (default today); must fall within the
    next 16 days for a live forecast. Returns {"matched_place", "source",
    "days": [...], "summary": {...}} or {"error": ...}. 'source' is 'live'
    (fresh Open-Meteo data), 'cached' (last good response, <48 h old, used
    because the service was unreachable) or 'local_outlook' (offline -- the
    project's own ML/climatology rainfall estimate only)."""
    from weather import chatbot  # lazy: chatbot imports this module

    resolved = chatbot.resolve_place(place)
    if resolved is None:
        return {"error": f"Couldn't find an Indian state, union territory, or city matching '{place}'."}

    try:
        days = max(1, min(int(days or 7), MAX_DAYS))
    except (TypeError, ValueError):
        days = 7
    today = date.today()
    try:
        start = date.fromisoformat(str(start_date)[:10]) if start_date else today
    except ValueError:
        return {"error": f"Couldn't parse the date '{start_date}'."}
    if start < today:
        return {"error": f"{start} is in the past -- use the rainfall lookup for observed data instead."}

    grid_lat, grid_lon = chatbot.nearest_cell(resolved["lat"], resolved["lon"])
    normals = _local_normals(grid_lat, grid_lon)
    wanted = [start + timedelta(days=i) for i in range(days)]

    base = {
        "matched_place": resolved["name"],
        "place_type": resolved["type"],
        "location": {"lat": resolved["lat"], "lon": resolved["lon"]},
    }

    live_error = None
    if start <= today + timedelta(days=MAX_DAYS - 1):
        try:
            payload, source = _fetch(resolved["lat"], resolved["lon"])
            out = _from_payload(payload, wanted, normals, grid_lat, grid_lon)
            if out:
                result = {**base, "source": source, "days": out, "summary": _summarise(out, resolved["name"])}
                result["fetched_at"] = payload.get("fetched_at")
                if source == "cached":
                    result["note"] = ("Live forecast service unreachable -- showing the last forecast "
                                      f"downloaded at {payload.get('fetched_at')}.")
                if len(out) < len(wanted):
                    result["note"] = (result.get("note", "") + " Live forecasts only reach "
                                      f"{MAX_DAYS} days ahead; later days omitted.").strip()
                return result
        except LiveForecastError as e:
            live_error = str(e)

    # Offline / out of range: the project's own rainfall-only outlook.
    out = []
    for d in wanted:
        local = chatbot.get_rainfall_forecast(resolved["name"], d.isoformat(), allow_live=False)
        if "error" in local:
            continue
        day = {"date": d.isoformat(), "rain_mm": local["predicted_mm"], "local_method": local["method"]}
        out.append(_analyse_day(day, normals.get(_doy(d))))
    if not out:
        return {"error": live_error or "No forecast available for that place and period."}
    result = {**base, "source": "local_outlook", "days": out, "summary": _summarise(out, resolved["name"])}
    result["note"] = (
        (live_error + " " if live_error else "")
        + "Showing the local model's rainfall outlook only (historical average for this time of "
        "year unless within its short-range window) -- not a real day-by-day forecast, and no "
        "temperature/wind data."
    )
    return result


def _from_payload(payload, wanted, normals, grid_lat, grid_lon):
    daily = payload["daily"]
    index = {t: i for i, t in enumerate(daily["time"])}

    def val(name, i):
        v = daily.get(name, [None] * len(daily["time"]))[i]
        return round(v, 1) if isinstance(v, float) else v

    out = []
    for d in wanted:
        i = index.get(d.isoformat())
        if i is None:
            continue
        code = daily["weather_code"][i]
        day = {
            "date": d.isoformat(),
            "condition": _WMO.get(code, "Unknown"),
            "weather_code": code,
            "temp_max_c": val("temperature_2m_max", i),
            "temp_min_c": val("temperature_2m_min", i),
            "feels_like_max_c": val("apparent_temperature_max", i),
            "rain_mm": val("precipitation_sum", i) or 0.0,
            "rain_chance_pct": val("precipitation_probability_max", i),
            "humidity_pct": val("relative_humidity_2m_mean", i),
            "wind_max_kmh": val("wind_speed_10m_max", i),
            "wind_gust_kmh": val("wind_gusts_10m_max", i),
            "uv_index": val("uv_index_max", i),
        }
        out.append(_analyse_day(day, normals.get(_doy(d))))
    return out


def forecast_day(place, date_str):
    """Single-day convenience wrapper: that day's entry plus place metadata, or
    None if the live forecast doesn't cover it (outside the next 16 days, or
    the service is unreachable) -- the caller then uses its local fallback."""
    try:
        d = date.fromisoformat(str(date_str)[:10])
    except ValueError:
        return None
    today = date.today()
    if not today <= d <= today + timedelta(days=MAX_DAYS - 1):
        return None
    result = forecast_place(place, days=1, start_date=d.isoformat())
    if "error" in result or result.get("source") == "local_outlook":
        return None
    day = result["days"][0]
    return {
        "matched_place": result["matched_place"],
        "place_type": result["place_type"],
        "target_date": day["date"],
        "predicted_mm": day["rain_mm"],
        "method": "live_forecast" if result["source"] == "live" else "cached_live_forecast",
        **{k: v for k, v in day.items() if k not in ("date", "rain_mm")},
        **({"note": result["note"]} if result.get("note") else {}),
    }

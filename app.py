"""
Local server for Nimbus -- AI Predictive Weather Analysis.

- Serves the interactive map page.
- GET  /api/years              lists the years available in "data/nc/" for the drawer.
- GET  /api/year/<year>        loads one of those years onto the map.
- POST /api/convert            validates an uploaded .nc file, saves it into
                                "data/nc/" and its CSV into "data/rainfall/",
                                then loads it onto the map.
- GET  /api/satellite/<date>   serves that day's NASA GIBS PNG from
                                "data/satellite/india_cloud/" (404 if the
                                downloader never filled in that date).
- GET  /api/forecast            rainfall (mm) for a place on any date, via
                                weather.chatbot.get_weather -- observed data for a
                                date already in the historical record, otherwise a
                                forecast (a live Open-Meteo forecast with temperature,
                                humidity, wind etc. within the next 16 days, else the
                                local ML/climatology rainfall estimate).
- GET  /api/outlook             day-by-day weather prediction for a place ('days' 1-16,
                                optional 'start_date') plus an analysis summary vs. the
                                place's normal, via weather.live_forecast.
- GET  /api/nowcast              predicts tomorrow's mean rainfall (mm) per macro-region
                                of India from the most recent downloaded satellite image,
                                via weather.nowcast_model's CNN.
- GET  /api/analysis            real computed trend/anomaly statistics for a place, via
                                weather.analysis (SQLite, precomputed by
                                `nimbus analyse --build`) -- 'year' for a single-year
                                summary, or 'start_year'+'end_year' for a trend.
- GET  /chat                   serves the rainfall chatbot page.
- GET  /api/models             lists Ollama models already pulled locally, for the
                                chat model picker.
- POST /api/chat                answers a natural-language rainfall question,
                                given the running conversation and an optional
                                'model' override.
"""
import json
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory

from weather import chatbot
from weather.nc_convert import NcFormatError, build_payload, save_uploaded_nc

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "rainfall"
NC_DIR = BASE_DIR / "data" / "nc"
WEB_DIR = BASE_DIR / "web"
SATELLITE_DIR = BASE_DIR / "data" / "satellite" / "india_cloud"
MAP_PAGE = "weather_map.html"

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB upload cap
app.json.compact = True  # debug=True would otherwise pretty-print every response

YEAR_RE = re.compile(r"(19|20)\d{2}")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _find_nc_for_year(year):
    matches = sorted(NC_DIR.glob(f"*{year}*.nc"))
    return matches[0] if matches else None


@app.route("/")
def index():
    return send_from_directory(WEB_DIR, MAP_PAGE)


@app.route("/api/years")
def api_years():
    years = set()
    for p in NC_DIR.glob("*.nc"):
        m = YEAR_RE.search(p.stem)
        if m:
            years.add(int(m.group(0)))
    return jsonify({"years": sorted(years)})


@lru_cache(maxsize=3)
def _year_payload_json(nc_path, mtime):
    # Compact JSON (~7 MB) rather than jsonify's debug-mode pretty-print (~20 MB),
    # cached so switching back to a recent year is instant. mtime is part of the
    # key so a re-uploaded file for the same year isn't served stale.
    return json.dumps(build_payload(nc_path), separators=(",", ":"))


@app.route("/api/year/<int:year>")
def api_year(year):
    nc_path = _find_nc_for_year(year)
    if nc_path is None:
        return jsonify({"error": f"No local .nc file found for {year}."}), 404

    try:
        body = _year_payload_json(str(nc_path), nc_path.stat().st_mtime)
    except NcFormatError as e:
        return jsonify({"error": str(e)}), 400
    except Exception:
        app.logger.exception("Failed to load %s", nc_path)
        return jsonify({"error": "Could not read that file."}), 500

    return Response(body, mimetype="application/json")


@app.route("/api/satellite/<date_str>")
def api_satellite(date_str):
    if not DATE_RE.match(date_str):
        return jsonify({"error": "Invalid date, expected YYYY-MM-DD."}), 400

    year_dir = SATELLITE_DIR / date_str[:4]
    filename = f"{date_str}.png"
    if not (year_dir / filename).exists():
        return jsonify({"error": f"No satellite image for {date_str}."}), 404

    return send_from_directory(year_dir, filename)


@app.route("/api/forecast")
def api_forecast():
    place = request.args.get("place", "")
    date_str = request.args.get("date", "")
    if not place or not date_str:
        return jsonify({"error": "Expected 'place' and 'date' query params."}), 400

    result = chatbot.get_weather(place, date_str)
    if "error" in result:
        return jsonify(result), 400
    return jsonify(result)


@app.route("/api/outlook")
def api_outlook():
    place = request.args.get("place", "")
    days = request.args.get("days", default=7, type=int)
    start_date = request.args.get("start_date") or None
    if not place:
        return jsonify({"error": "Expected a 'place' query param."}), 400

    result = chatbot.get_weather_forecast(place, start_date, days)
    if "error" in result:
        return jsonify(result), 400
    return jsonify(result)


@app.route("/api/analysis")
def api_analysis():
    place = request.args.get("place", "")
    year = request.args.get("year", type=int)
    start_year = request.args.get("start_year", type=int)
    end_year = request.args.get("end_year", type=int)
    if not place or (not year and not (start_year and end_year)):
        return jsonify({"error": "Expected 'place' with either 'year', or both 'start_year' and 'end_year'."}), 400

    result = chatbot.get_rainfall_analysis(place, year, start_year, end_year)
    if "error" in result:
        return jsonify(result), 400
    return jsonify(result)


@app.route("/api/nowcast")
def api_nowcast():
    try:
        from weather.nowcast_model import predict_nowcast  # lazy: torch is an optional install (see pyproject.toml)
    except ImportError:
        return jsonify({
            "error": "Satellite nowcasting isn't available -- torch isn't installed. "
                     "Run `uv sync --extra torch` (or "
                     "`pip install torch --extra-index-url https://download.pytorch.org/whl/cpu`) to enable it."
        }), 503

    result = predict_nowcast()
    if "error" in result:
        return jsonify(result), 400
    return jsonify(result)


@app.route("/chat")
def chat_page():
    return send_from_directory(WEB_DIR, "chat.html")


@app.route("/api/models")
def api_models():
    try:
        models = chatbot.list_models()
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    return jsonify({"models": models, "default": chatbot.MODEL})


@app.route("/api/chat", methods=["POST"])
def api_chat():
    body = request.get_json(silent=True) or {}
    messages = body.get("messages")
    model = body.get("model") or None
    compute = body.get("compute") or None
    if not isinstance(messages, list) or not messages:
        return jsonify({"error": "Expected a non-empty 'messages' list."}), 400
    if model is not None and not isinstance(model, str):
        return jsonify({"error": "'model' must be a string."}), 400
    if compute not in (None, "auto", "cpu"):
        return jsonify({"error": "'compute' must be 'auto' or 'cpu'."}), 400

    try:
        updated_messages, reply, images = chatbot.chat(messages, model=model, compute=compute)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    except Exception:
        app.logger.exception("Chat turn failed")
        return jsonify({"error": "Something went wrong answering that — please try again."}), 500

    return jsonify({
        "messages": chatbot.serialize_messages(updated_messages),
        "reply": reply,
        "images": images,
    })


@app.route("/api/convert", methods=["POST"])
def api_convert():
    uploaded = request.files.get("ncfile")
    if uploaded is None or uploaded.filename == "":
        return jsonify({"error": "No file uploaded."}), 400
    if not uploaded.filename.lower().endswith(".nc"):
        return jsonify({"error": "Please upload a .nc NetCDF file."}), 400

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tmp:
            uploaded.save(tmp.name)
            tmp_path = tmp.name

        nc_path, csv_path, payload = save_uploaded_nc(tmp_path, str(NC_DIR), str(DATA_DIR))
    except NcFormatError as e:
        return jsonify({"error": str(e)}), 400
    except Exception:
        app.logger.exception("Failed to parse uploaded .nc file")
        return jsonify({"error": "Could not read that file — is it a valid NetCDF (.nc) file?"}), 400
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    payload["nc_filename"] = os.path.basename(nc_path)
    payload["csv_filename"] = os.path.basename(csv_path)
    return jsonify(payload)


def main():
    # threaded=True so a slow request (e.g. Ollama chat inference) doesn't block
    # every other request -- the dev server is single-threaded by default.
    # use_reloader=False: the stat-reloader forks a second full process (double
    # the RAM) to watch for file changes, not worth it on a memory-constrained machine.
    app.run(debug=True, port=5050, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()

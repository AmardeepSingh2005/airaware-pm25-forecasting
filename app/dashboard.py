import json
import logging
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
IST = ZoneInfo("Asia/Kolkata")
LOGGER = logging.getLogger(__name__)
REPORT_URL = "https://github.com/AmardeepSingh2005/airaware-pm25-forecasting/blob/main/MODEL_EVALUATION.md"
FILES = {
    "pollution": ROOT / "data/raw/pm25_new_delhi_recent_90d.csv",
    "predictions": ROOT / "reports/hourly_model_predictions.csv",
    "importance": ROOT / "reports/feature_importance.csv",
}

OPENAQ_SENSOR_ID = 23534
DELHI = {"latitude": 28.6139, "longitude": 77.2090}
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_UNITS = {"temperature_unit": "celsius", "wind_speed_unit": "kmh", "precipitation_unit": "mm"}

def openaq_api_key():
    """Read server-side credentials; never display or store them in source code."""
    key = os.getenv("OPENAQ_API_KEY", "").strip()
    if not key:
        try:
            key = str(st.secrets.get("OPENAQ_API_KEY", "")).strip()
        except Exception:
            # Streamlit raises a secrets-specific exception if no secrets file exists.
            pass
    return key

def fetch_json(url, params=None, headers=None, timeout=25):
    """Shared JSON client for OpenAQ and Open-Meteo."""
    if params:
        url += "?" + urlencode(params)
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "AirAware-Student-Research/1.0", **(headers or {})})
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))

def openaq_request(path, api_key, params=None):
    payload = fetch_json("https://api.openaq.org/v3/" + path, params, {"X-API-Key": api_key}, timeout=20)
    if not isinstance(payload.get("results"), list):
        raise ValueError("OpenAQ returned an unexpected response.")
    return payload

def parse_openaq_hours(rows, start, end):
    """Use the end of each measured hour, consistent with OpenAQ timestamps."""
    records = []
    for row in rows:
        parameter = row.get("parameter") or {}
        if parameter.get("name", "").lower() != "pm25":
            continue
        units = str(parameter.get("units", "")).replace("μ", "µ").replace("³", "3").lower()
        if units not in {"µg/m3", "ug/m3"}:
            continue
        if (row.get("flagInfo") or {}).get("hasFlags"):
            continue
        period = row.get("period") or {}
        timestamp = (period.get("datetimeTo") or {}).get("utc")
        records.append({"datetime_utc": timestamp, "pm25": row.get("value")})
    frame = pd.DataFrame(records, columns=["datetime_utc", "pm25"])
    frame["datetime_utc"] = pd.to_datetime(frame["datetime_utc"], utc=True, errors="coerce")
    frame["pm25"] = pd.to_numeric(frame["pm25"], errors="coerce").astype(float)
    frame = frame.dropna(subset=["datetime_utc", "pm25"])
    frame = frame[frame["pm25"].map(math.isfinite) & frame["pm25"].ge(0)]
    frame = frame[frame["datetime_utc"].gt(start) & frame["datetime_utc"].le(end)]
    frame = frame.sort_values("datetime_utc").drop_duplicates("datetime_utc").reset_index(drop=True)
    frame["datetime_ist"] = frame["datetime_utc"].dt.tz_convert(IST)
    return frame

@st.cache_data(ttl=900, max_entries=16, show_spinner=False)
def fetch_recent_openaq(days, api_key):
    """Fetch only the chosen recent window; never modify the training CSV."""
    if days not in (0, 7, 14, 15, 30, 90):
        raise ValueError("Unsupported observation window.")
    end = pd.Timestamp.now(tz="UTC")
    start = end.tz_convert(IST).normalize().tz_convert("UTC") if days == 0 else end - pd.Timedelta(days=days)
    rows = []
    limit = 1000
    for page in range(1, 6):
        payload = openaq_request(f"sensors/{OPENAQ_SENSOR_ID}/hours", api_key, {
            "datetime_from": start.isoformat(), "datetime_to": end.isoformat(),
            "limit": limit, "page": page,
        })
        batch = payload["results"]
        rows.extend(batch)
        meta = payload.get("meta") or {}
        try:
            found = int(meta.get("found"))
        except (TypeError, ValueError):
            found = None
        page_limit = int(meta.get("limit") or limit)
        if not batch or (found is not None and len(rows) >= found) or len(batch) < page_limit:
            break
    else:
        raise ValueError("OpenAQ pagination limit reached; select a shorter window.")
    frame = parse_openaq_hours(rows, start, end)
    frame.attrs["retrieved_at"] = pd.Timestamp.now(tz="UTC")
    return frame, start, end, len(rows)

@st.cache_data(ttl=900, max_entries=8, show_spinner=False)
def latest_openaq_sensor_time(api_key):
    payload = openaq_request(f"sensors/{OPENAQ_SENSOR_ID}", api_key)
    if not payload["results"]:
        return pd.NaT
    return pd.to_datetime((payload["results"][0].get("datetimeLast") or {}).get("utc"),
                          utc=True, errors="coerce")

@st.cache_data(ttl=900, show_spinner=False)
def fetch_live_air_quality():
    payload = fetch_json("https://air-quality-api.open-meteo.com/v1/air-quality", {
        **DELHI, "current": "pm2_5", "hourly": "pm2_5", "forecast_hours": 48, "timezone": "Asia/Kolkata"})
    hourly = payload.get("hourly", {})
    if not hourly.get("time") or not hourly.get("pm2_5"):
        raise ValueError("The API returned no hourly PM2.5 forecast.")
    if len(hourly["time"]) != len(hourly["pm2_5"]):
        raise ValueError("Forecast timestamps and values have different lengths.")
    payload["_airaware_fetched_at"] = datetime.now(timezone.utc).isoformat()
    return payload
@st.cache_resource
def get_supabase_client():
    """Create one reusable Supabase client using local/cloud secrets."""
    from supabase import create_client
    url = st.secrets.get("SUPABASE_URL")
    key = st.secrets.get("SUPABASE_SECRET_KEY") or st.secrets.get("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        raise RuntimeError("Supabase URL or backend secret key is missing.")
    return create_client(url, key)

def local_timestamp(value):
    """Open-Meteo timestamps are in the requested Asia/Kolkata timezone."""
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return pd.NaT
    return ts.tz_localize(IST) if ts.tzinfo is None else ts.tz_convert(IST)

WEATHER_FIELDS = ("temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m")

def parse_current_weather(payload):
    """Validate current modelled weather without treating missing data as zero."""
    current = payload.get("current")
    if not isinstance(current, dict):
        raise ValueError("Missing current weather data.")
    valid_time = local_timestamp(current.get("time"))
    if pd.isna(valid_time):
        raise ValueError("Missing current weather timestamp.")
    values = {}
    for name in WEATHER_FIELDS:
        try:
            value = float(current.get(name))
        except (TypeError, ValueError):
            value = float("nan")
        if not math.isfinite(value) or (name != "temperature_2m" and value < 0) or (name == "relative_humidity_2m" and value > 100):
            value = float("nan")
        values[name] = value
    if all(pd.isna(value) for value in values.values()):
        raise ValueError("No valid current weather values.")
    try:
        interval = int(current.get("interval", 0))
    except (TypeError, ValueError):
        interval = 0
    return values, valid_time, interval

@st.cache_data(ttl=900, show_spinner=False)
def fetch_current_weather():
    payload = fetch_json(WEATHER_URL, {**DELHI, **WEATHER_UNITS, "current": ",".join(WEATHER_FIELDS),
                                      "timezone": "Asia/Kolkata", "forecast_days": 1}, timeout=12)
    values, valid_time, interval = parse_current_weather(payload)
    return values, valid_time, interval, datetime.now(timezone.utc)

def weather_metric(value, unit, digits=1):
    return f"{value:.{digits}f} {unit}" if pd.notna(value) else "Unavailable"

def prepare_live_forecast(payload):
    """Return valid future hours within the next 24 hours, not the next 24 rows."""
    current = payload.get("current", {})
    current_time = local_timestamp(current.get("time"))
    fetched = pd.to_datetime(payload.get("_airaware_fetched_at"), utc=True, errors="coerce")
    if pd.isna(fetched):
        raise ValueError("Missing forecast retrieval timestamp.")
    reference = max(current_time, fetched.tz_convert(IST)) if pd.notna(current_time) else fetched.tz_convert(IST)
    current_value = pd.to_numeric(current.get("pm2_5"), errors="coerce")
    if pd.isna(current_value) or not math.isfinite(current_value) or current_value < 0:
        current_value = float("nan")
    hourly = payload.get("hourly", {})
    forecast = pd.DataFrame({"time": hourly.get("time", []), "pm2_5": hourly.get("pm2_5", [])})
    forecast["time"] = pd.to_datetime(forecast["time"].map(local_timestamp), utc=True).dt.tz_convert(IST)
    forecast["pm2_5"] = pd.to_numeric(forecast["pm2_5"], errors="coerce")
    forecast = forecast.dropna(subset=["time", "pm2_5"])
    forecast = forecast[forecast["pm2_5"].map(math.isfinite) & forecast["pm2_5"].ge(0)]
    forecast = forecast.sort_values("time").drop_duplicates("time")
    future = forecast.loc[(forecast["time"] > reference) & (forecast["time"] <= reference + pd.Timedelta(hours=24))].copy()
    return current_value, current_time, fetched, future

def save_forecast_snapshots(future, fetched):
    """Store exactly the displayed forecast values; issued_at is retrieval time."""
    rows = []
    for row in future.itertuples(index=False):
        valid_utc = row.time.tz_convert("UTC")
        rows.append({
            "provider": "open-meteo",
            "location": "New Delhi",
            "issued_at": fetched.isoformat(),
            "valid_at": valid_utc.isoformat(),
            "forecast_horizon_hours": (valid_utc - fetched).total_seconds() / 3600,
            "predicted_pm25": float(row.pm2_5),
        })
    if not rows:
        return 0
    get_supabase_client().table("forecast_snapshots").upsert(rows, on_conflict="provider,location,issued_at,valid_at").execute()
    return len(rows)

def correlation_description(corr):
    if pd.isna(corr):
        return "Correlation unavailable (insufficient or constant values)."
    if corr == 0:
        return "No linear correlation."
    strength = abs(corr)
    level = ("Very weak" if strength < .2 else "Weak" if strength < .4 else
             "Moderate" if strength < .6 else "Strong" if strength < .8 else "Very strong")
    return f"{level} {'positive' if corr > 0 else 'negative'} correlation."

def plot_segments(ax, series, color, linewidth=1.4, fill=False, label=None):
    """Do not connect observations separated by more than one hour."""
    series = series.dropna().sort_index()
    groups = series.index.to_series().diff().gt(pd.Timedelta(hours=1)).cumsum()
    for i, (_, segment) in enumerate(series.groupby(groups)):
        ax.plot(segment.index, segment.to_numpy(dtype=float), color=color,
                linewidth=linewidth, marker=".", markersize=2,
                label=label if i == 0 else None)
        if fill:
            ax.fill_between(segment.index, segment.to_numpy(dtype=float), color=color, alpha=.12)

def report_comparison():
    """Read the documented 304-example experiment, without retraining models."""
    path = ROOT / "MODEL_EVALUATION.md"
    if not path.exists():
        return None
    body = path.read_text(encoding="utf-8-sig")
    heading = "## 4. Machine-Learning Model Comparison"
    if heading not in body:
        return None
    body = body.split(heading, 1)[1].split("\n## ", 1)[0]
    rows = []
    for line in body.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip().replace("**", "") for c in line.strip("|").split("|")]
        if len(cells) != 3:
            continue
        try:
            rows.append((cells[0], float(cells[1]), float(cells[2])))
        except ValueError:
            continue
    if not rows:
        return None
    return pd.DataFrame(rows, columns=["Model", "MAE (µg/m³)", "RMSE (µg/m³)"]).set_index("Model").sort_values("MAE (µg/m³)")

st.set_page_config(page_title="AirAware | Air Quality Intelligence", page_icon="🌿", layout="wide", initial_sidebar_state="expanded")

# AirAware visual system: deep navy, emerald teal, and mist white.
st.markdown(
    """
<style>
:root { --aa-primary:#087f73; --aa-navy:#103b43; --aa-ink:#163942; --aa-muted:#536572; --aa-line:#dbe7e4; --aa-mist:#f1f6f5; }
.stApp { background:var(--aa-mist); color:var(--aa-ink); }
[data-testid="stHeader"] { background:rgba(241,246,245,.94); }
[data-testid="stSidebar"] { background:#fff; border-right:1px solid var(--aa-line); }
[data-testid="stSidebar"] > div:first-child { padding-top:1.3rem; }
[data-testid="stSidebar"] h2 { color:var(--aa-navy); letter-spacing:-.045em; }
[data-testid="stSidebar"] h3 { color:var(--aa-ink); font-size:.94rem; }
[data-testid="stSidebar"] a { color:var(--aa-primary); font-weight:550; }
.block-container { max-width:1440px; padding-top:2rem; padding-bottom:2.5rem; }
.hero { position:relative; overflow:hidden; isolation:isolate; background:linear-gradient(120deg,#103b43 10%,#14564f 100%); border:1px solid #18574f; border-radius:20px; padding:1.65rem 2rem; margin-bottom:.65rem; box-shadow:0 8px 24px rgba(16,59,67,.10); }
.hero::before,.hero::after { content:""; position:absolute; z-index:-1; pointer-events:none; width:300px; height:300px; border:1px solid rgba(170,239,218,.17); border-radius:50%; right:-65px; top:-155px; }
.hero::after { width:420px; height:420px; right:-130px; top:-215px; }
.hero h1 { color:#fff; font-size:clamp(1.65rem,3.1vw,2.65rem); line-height:1.14; letter-spacing:-.045em; font-weight:800; margin:.4rem 0 .55rem; padding:0; }
.hero p { color:#d7ebe7; font-size:.98rem; line-height:1.55; margin:0; max-width:850px; }
.eyebrow { color:#a5e7d5; font-size:.72rem; font-weight:750; letter-spacing:.13em; text-transform:uppercase; }
.hero-tags { display:flex; flex-wrap:wrap; gap:.5rem; margin-top:1rem; }
.hero-tags span { font-size:.72rem; color:#d7f1e9; border:1px solid #6aa99a; border-radius:999px; padding:.28rem .65rem; }
.section-title { font-size:1.18rem; font-weight:750; letter-spacing:-.02em; color:var(--aa-ink); margin:.25rem 0; }
.muted { color:var(--aa-muted); font-size:.88rem; }
[data-testid="stMetric"] { background:#fff; border:1px solid var(--aa-line); border-radius:14px; padding:1rem 1.1rem; box-shadow:0 3px 10px rgba(16,59,67,.035); min-height:108px; }
[data-testid="stMetricLabel"] p { font-size:.82rem; color:var(--aa-muted); }
[data-testid="stMetricValue"] { font-size:clamp(1.25rem,2.1vw,1.8rem); color:var(--aa-ink); font-weight:750; letter-spacing:-.035em; }
[data-testid="stCaptionContainer"] { color:var(--aa-muted); }
.stTabs [data-baseweb="tab-list"] { gap:.45rem; background:#fff; border:1px solid var(--aa-line); border-radius:12px; padding:.35rem; }
.stTabs [data-baseweb="tab"] { min-height:2.65rem; height:auto; padding:.55rem .85rem; font-weight:650; color:var(--aa-muted); border-radius:8px; white-space:nowrap; }
.stTabs [data-baseweb="tab"]:hover { color:var(--aa-primary); background:#edf6f3; }
.stTabs [aria-selected="true"] { color:#08665c!important; background:#e1f1ec; }
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"] { display:none; }
[data-testid="stDataFrame"], [data-testid="stExpander"] { border:1px solid var(--aa-line); border-radius:12px; overflow:hidden; background:#fff; }
[data-testid="stImage"] img { border-radius:12px; }
.stButton button,.stDownloadButton button { border-radius:9px; border:1px solid #a7c9c0; font-weight:650; }
.stButton button:hover,.stDownloadButton button:hover { border-color:var(--aa-primary); color:var(--aa-primary); }
.stButton button:focus-visible,.stDownloadButton button:focus-visible { outline:2px solid var(--aa-primary); outline-offset:3px; }
.aqi-card { background:#fff; border:1px solid var(--aa-line); border-radius:18px; padding:1.2rem 1.5rem; margin:1rem 0; box-shadow:0 4px 14px rgba(16,59,67,.045); }
.aqi-character { font-size:3rem; animation:floaty 2.4s ease-in-out infinite; display:inline-block; margin-bottom:.4rem; }
.aqi-note { font-size:.88rem; color:var(--aa-muted); line-height:1.55; }
.aqi-scale { display:grid; grid-template-columns:repeat(6,minmax(0,1fr)); gap:5px; margin:12px 0 18px; }
.aqi-segment { min-width:0; text-align:center; font-size:.72rem; color:var(--aa-ink); overflow-wrap:anywhere; }
.aqi-segment[aria-current="true"] { font-weight:750; }
@keyframes floaty { 0%,100% { transform:translateY(0); } 50% { transform:translateY(-6px); } }
@media (prefers-reduced-motion:reduce) { .aqi-character { animation:none; } }
@media (max-width:640px) { .block-container { padding-left:1rem; padding-right:1rem; } .hero { padding:1.2rem; border-radius:15px; } .aqi-card { padding:1rem .7rem; } .aqi-segment { font-size:.63rem; } }
</style>
""",
    unsafe_allow_html=True,
)

# Load source files safely.
missing = [str(p.relative_to(ROOT)) for p in FILES.values() if not p.exists()]
if missing:
    st.error("AirAware could not find the files needed to render the analytics.")
    st.write("Missing files:")
    for item in missing:
        st.code(item)
    st.info("Confirm the data/ and reports/ folders exist in the project and are committed to GitHub.")
    st.stop()

pollution = pd.read_csv(FILES["pollution"])
predictions = pd.read_csv(FILES["predictions"])
importance = pd.read_csv(FILES["importance"])

# Normalize columns used by the dashboard.
if "datetime_utc" not in pollution or "pm25" not in pollution:
    st.error("The pollution dataset needs 'datetime_utc' and 'pm25' columns.")
    st.stop()

pollution["datetime_utc"] = pd.to_datetime(pollution["datetime_utc"], utc=True, errors="coerce")
pollution["pm25"] = pd.to_numeric(pollution["pm25"], errors="coerce")
pollution = pollution.dropna(subset=["datetime_utc", "pm25"]).sort_values("datetime_utc").drop_duplicates("datetime_utc")
if pollution.empty:
    st.error("No valid PM2.5 observations were found in the saved dataset.")
    st.stop()

first_time = pollution["datetime_utc"].min()
last_time = pollution["datetime_utc"].max()
pollution["datetime_ist"] = pollution["datetime_utc"].dt.tz_convert(IST)
period_label = f"{first_time.tz_convert(IST):%d %b %Y} – {last_time.tz_convert(IST):%d %b %Y} (IST)"

# Sidebar navigation keeps the existing multipage Research Findings page intact.
with st.sidebar:
    st.markdown("## 🌿 AirAware")
    st.caption("Air Quality Intelligence")
    st.divider()
    st.markdown("### 📍 Study Location")
    st.write("New Delhi, India")
    st.markdown("### 📊 Data Sources")
    st.markdown("[OpenAQ](https://openaq.org/)")
    st.markdown("[Open-Meteo](https://open-meteo.com/)")
    st.divider()
    st.markdown("### 💻 Project Resources")
    st.markdown("[GitHub Repository](https://github.com/AmardeepSingh2005/airaware-pm25-forecasting)")
    st.markdown("[Model Evaluation](https://github.com/AmardeepSingh2005/airaware-pm25-forecasting/blob/main/MODEL_EVALUATION.md)")
    st.divider()
    st.caption("Developed by Amardeep Singh")
    st.caption("B.Tech CSE – AI & ML")
    st.caption("DAVIET, Jalandhar")
    st.caption("Student Research Project")
    st.caption("Historical analysis + external modelled forecasts")

# Header hero
st.markdown(
    f"""
    <div class="hero">
      <div class="eyebrow">AIR QUALITY ANALYTICS · NEW DELHI</div>
      <h1>AirAware | Air Quality Intelligence</h1>
<p>Explore current modelled air quality, historical PM2.5 trends, weather relationships and one-hour-ahead forecasting research for New Delhi.</p>
      <div class="hero-tags"><span>New Delhi, India</span><span>PM2.5 analytics</span><span>Forecasting research</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

live_tab, explore_tab, weather_tab, model_tab, quality_tab = st.tabs([
    "Live Forecast", "Explore PM2.5", "Weather Analysis", "Model Evaluation", "Data Quality"])

def style_axis(ax):
    ax.set_facecolor("#ffffff")
    ax.grid(True, axis="y", color="#e2ebe8", linewidth=.8, linestyle="--")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#dbe7e4")
    ax.tick_params(colors="#536572", labelsize=9)
    for axis in (ax.xaxis, ax.yaxis):
        axis.label.set_color("#536572")

def new_plot(size):
    fig, ax = plt.subplots(figsize=size, dpi=110)
    fig.patch.set_facecolor("#fff")
    return fig, ax

def show_plot(fig, ax, *, rotate=False, style=True):
    if style:
        style_axis(ax)
    if rotate:
        fig.autofmt_xdate()
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

def retrieved_label(frame):
    stamp = frame.attrs.get("retrieved_at")
    return f"{stamp.tz_convert(IST):%d %b %Y, %H:%M} IST" if stamp is not None else "Unavailable — refresh data"

def metrics(items):
    for column, (label, value) in zip(st.columns(len(items)), items):
        column.metric(label, value)

def csv_download(frame, label, filename, **kwargs):
    st.download_button(label, frame.to_csv(index=False), file_name=filename, mime="text/csv", **kwargs)

def pollution_plot(frame, ylabel, xlabel, date_format, *, linewidth=1.4, rotate=False):
    fig, ax = new_plot((11, 4.1))
    plot_segments(ax, frame.set_index("datetime_ist")["pm25"].sort_index(), "#087f73", linewidth=linewidth, fill=True)
    ax.set(ylabel=ylabel, xlabel=xlabel)
    ax.xaxis.set_major_formatter(mdates.DateFormatter(date_format, tz=IST))
    show_plot(fig, ax, rotate=rotate)
# PM2.5 bands: upper limit, label, description, colour, character, advisory.
PM25_BANDS = [
    (30, "Good", "Low pollution", "#2eaf57", "😊", "Relatively low PM2.5 pollution."),
    (60, "Satisfactory", "Lower pollution", "#8bc34a", "🙂", "Sensitive individuals should remain aware."),
    (90, "Moderate", "Caution", "#f4c542", "😐", "Sensitive groups should reduce prolonged outdoor exertion."),
    (120, "Poor", "High pollution", "#f28c28", "😷", "Consider limiting prolonged outdoor activity."),
    (250, "Very Poor", "Very high pollution", "#e53935", "🤒", "Reduce outdoor exposure."),
    (float("inf"), "Severe", "Hazardous", "#7b1e1e", "😨", "Avoid unnecessary outdoor exertion."),
]

def get_pm25_status(pm):
    values = ("Unavailable", "Unknown", "#7a8796", "❔", "Air quality data is unavailable.") if pd.isna(pm) or pm < 0 else next(band[1:] for band in PM25_BANDS if pm <= band[0])
    return dict(zip(("label", "simple", "color", "emoji", "advice"), values))

def pollution_alert(status, mean):
    label = status["label"]
    if label in {"Poor", "Very Poor", "Severe"}:
        message = f"Forecast pollution alert: {label} · estimated next-24-hour mean {mean:.1f} µg/m³. {status['advice']}"
        (st.warning if label == "Poor" else st.error)(message)
        if st.session_state.get("pollution_alert_category") != label:
            st.toast(message, icon="⚠️")
    st.session_state["pollution_alert_category"] = label

def render_air_quality_card(status, mean):
    bands = [(label, color) for _, label, _, color, _, _ in PM25_BANDS]
    segments = "".join(
        f'<div class="aqi-segment" aria-current="{str(label == status["label"]).lower()}">'
        f'<div style="height:20px;font-weight:bold;">{"▼" if label == status["label"] else "&nbsp;"}</div>'
        f'<div style="height:12px;background:{color};border-radius:4px;"></div>{label}</div>'
        for label, color in bands
    )
    value = f"{mean:.1f} µg/m³" if pd.notna(mean) else "Unavailable"
    text_color = {"Good": "#16743b", "Satisfactory": "#4b731b", "Moderate": "#806000", "Poor": "#a44d0a", "Very Poor": "#b42323"}.get(status["label"], status["color"])
    # A category is shown only when all 24 hourly values are available.
    st.markdown(f"""
<div class="aqi-card" style="border-left:6px solid {status['color']};text-align:center;">
<div class="section-title">Estimated next-24-hour PM2.5 category</div>
<div class="aqi-character" style="font-size:4rem;">{status['emoji']}</div>
<div style="font-size:2rem;font-weight:800;color:{text_color};">{status['label']}</div>
<div style="font-size:1.5rem;font-weight:700;color:#163942;">{value}</div>
<div class="aqi-scale">{segments}</div>
<div class="aqi-note">{status['advice']}</div>
<div class="aqi-note">Forecast-based PM2.5 category using Indian 24-hour concentration bands; not official AQI or a guarantee of safety.</div>
</div>
""", unsafe_allow_html=True)

with explore_tab:
    st.subheader("Explore PM2.5 — New Delhi")
    mode = st.radio("Data source", ["Historical Research", "Latest OpenAQ Observations"],
                    horizontal=True, key="explore_data_mode")
    if mode == "Historical Research":
        st.markdown('<div class="section-title">🔎 Explore the pollution history</div>', unsafe_allow_html=True)
        st.markdown('<div class="muted">Filter the date window to focus on a particular part of the saved dataset.</div>', unsafe_allow_html=True)
        st.caption(f"Source: OpenAQ · Fixed historical dataset: {period_label}")
        min_date = pollution["datetime_ist"].min().date()
        max_date = pollution["datetime_ist"].max().date()
        date_range = st.date_input("Date range (IST)", value=(min_date, max_date), min_value=min_date, max_value=max_date)
        filtered = pollution[pollution["datetime_ist"].dt.date.between(*date_range)] if isinstance(date_range, tuple) and len(date_range) == 2 else pollution
        if filtered.empty:
            st.warning("No observations fall inside this date range.")
        else:
            metrics([
                ("Readings in range", f"{len(filtered):,}"),
                ("Median in range", f"{filtered['pm25'].median():.1f} µg/m³"),
                ("Peak in range", f"{filtered['pm25'].max():.1f} µg/m³"),
            ])
            pollution_plot(filtered, "PM2.5 (µg/m³)", "Time (IST)", "%d %b")
            st.caption("Peaks show higher measured PM2.5 during the selected research period. Blank spaces indicate missing observations, not zero pollution.")
            export = filtered[["datetime_ist", "pm25"]].rename(columns={"datetime_ist": "Time (IST)", "pm25": "PM2.5 (µg/m³)"})
            with st.expander("View filtered observations (latest 100)"):
                st.dataframe(export.tail(100), width="stretch", hide_index=True)
            csv_download(export, "Download filtered observations (CSV)", "airaware_pm25_history.csv")
    else:
        st.caption(f"Source: OpenAQ API v3 · Sensor {OPENAQ_SENSOR_ID} · Measured hourly averages, not model predictions.")
        st.info("Recent observations are fetched separately. Your original research dataset and model evaluation remain unchanged.")
        days = st.selectbox("Observation window", [7, 14, 30, 90], index=0,
                            format_func=lambda d: f"Last {d} days", key="openaq_days")
        if st.button("Refresh OpenAQ observations", key="refresh_openaq"):
            fetch_recent_openaq.clear()
            latest_openaq_sensor_time.clear()
        api_key = openaq_api_key()
        if not api_key:
            st.warning("OpenAQ API key not configured. Historical Research remains available.")
            st.caption("Add OPENAQ_API_KEY to .streamlit/secrets.toml or your Streamlit Cloud secrets. Get your key from https://explore.openaq.org/account.")
        else:
            try:
                with st.spinner("Retrieving recent OpenAQ observations..."):
                    recent_obs, window_start, retrieved, received = fetch_recent_openaq(days, api_key)
                st.caption(f"Last retrieved: {retrieved_label(recent_obs)} · 15-minute cache · Selected window: {window_start.tz_convert(IST):%d %b %Y %H:%M} to {retrieved.tz_convert(IST):%d %b %Y %H:%M} IST")
                if recent_obs.empty:
                    st.warning("No valid hourly PM2.5 observations from this sensor in the selected window. Try a longer window. Missing data is not zero pollution.")
                    try:
                        sensor_last = latest_openaq_sensor_time(api_key)
                        if pd.notna(sensor_last):
                            st.caption(f"Last measurement reported in sensor metadata: {sensor_last.tz_convert(IST):%d %b %Y, %I:%M %p} IST.")
                    except (HTTPError, URLError, ValueError, TimeoutError):
                        st.caption("Sensor metadata is temporarily unavailable.")
                else:
                    latest_obs = recent_obs.iloc[-1]
                    metrics([
                        ("Latest observed PM2.5", f"{latest_obs['pm25']:.1f} µg/m³"),
                        ("Mean of available hours", f"{recent_obs['pm25'].mean():.1f} µg/m³"),
                        ("Peak observed PM2.5", f"{recent_obs['pm25'].max():.1f} µg/m³"),
                        ("Valid hourly observations", f"{len(recent_obs):,}"),
                    ])
                    st.caption(f"Most recent observation (hour ending): {latest_obs['datetime_ist']:%d %b %Y, %I:%M %p} IST · {received - len(recent_obs):,} returned rows excluded by validation or deduplication.")
                    if retrieved - latest_obs["datetime_utc"] > pd.Timedelta(hours=24):
                        st.warning("The latest valid observation is older than 24 hours. The provider may be delayed or the sensor may no longer report. This is not a current reading.")
                    st.markdown("### Recent measured PM2.5 trend")
                    pollution_plot(recent_obs, "Observed PM2.5 (µg/m³)", "Hour ending (IST)", "%d %b %H:%M", linewidth=1.7, rotate=True)
                    st.caption("Rising lines show increasing measured PM2.5; peaks identify the highest observed concentrations. Gaps represent unavailable or excluded hours. Flagged, negative, invalid and duplicate values are excluded. One sensor does not represent all of Delhi.")
                    export = recent_obs[["datetime_ist", "pm25"]].rename(columns={"datetime_ist": "Hour ending (IST)", "pm25": "PM2.5 (µg/m³)"})
                    with st.expander("View recent observations (latest 100)"):
                        st.dataframe(export.tail(100).iloc[::-1], width="stretch", hide_index=True)
                    csv_download(export, "Download recent OpenAQ observations (CSV)", "airaware_openaq_recent.csv", key="download_openaq_recent")
            except HTTPError as exc:
                if exc.code in (401, 403):
                    st.error("OpenAQ rejected the API credentials. Check your API key and account access.")
                elif exc.code == 429:
                    st.warning("OpenAQ rate limit reached. Try again later; do not repeatedly refresh.")
                else:
                    st.error(f"OpenAQ request failed (HTTP {exc.code}). Historical Research remains available.")
            except (URLError, TimeoutError, ValueError, OSError):
                st.error("Recent OpenAQ data could not be retrieved or processed. Try a shorter window or refresh later. Historical Research remains available.")

WEATHER_CORRELATION_LABELS = {
    "Temperature (°C)": ("temperature_2m", "#c66d1c"),
    "Relative humidity (%)": ("relative_humidity_2m", "#368ac7"),
    "Precipitation (mm)": ("precipitation", "#7666a8"),
    "Wind speed (km/h)": ("wind_speed_10m", "#087f73"),
}

def parse_recent_weather(payload, start, end):
    """Read UTC hourly weather model values and exclude future times."""
    hourly = payload.get("hourly") or {}
    times = hourly.get("time", [])
    if not times or any(not isinstance(hourly.get(col), list) or len(hourly[col]) != len(times) for col in WEATHER_FIELDS):
        raise ValueError("Incomplete hourly weather response.")
    frame = pd.DataFrame({"weather_time": pd.to_datetime(times, utc=True, errors="coerce"),
                          **{col: hourly[col] for col in WEATHER_FIELDS}})
    for col in WEATHER_FIELDS:
        values = pd.to_numeric(frame[col], errors="coerce").astype(float)
        values = values.where(values.map(math.isfinite))
        if col != "temperature_2m":
            values = values.where(values >= 0)
        if col == "relative_humidity_2m":
            values = values.where(values <= 100)
        frame[col] = values
    frame = frame.dropna(subset=["weather_time"]).sort_values("weather_time").drop_duplicates("weather_time")
    return frame.loc[frame["weather_time"].between(start - pd.Timedelta(minutes=30), end)].reset_index(drop=True)

@st.cache_data(ttl=900, max_entries=16, show_spinner=False)
def fetch_recent_weather(start, end):
    """Forecast API recent model history, including today; no future values used."""
    # UTC calendar dates avoid half-hour timezone grid ambiguities.
    past_days = max(1, (pd.Timestamp.now(tz="UTC").normalize() - start.normalize()).days)
    if past_days > 92:
        raise ValueError("Weather history exceeds the supported API window.")
    payload = fetch_json(WEATHER_URL, {**DELHI, **WEATHER_UNITS, "hourly": ",".join(WEATHER_FIELDS),
                                      "timezone": "GMT", "past_days": past_days, "forecast_days": 1})
    frame = parse_recent_weather(payload, start, end)
    frame.attrs["retrieved_at"] = pd.Timestamp.now(tz="UTC")
    return frame

def match_recent_weather(observations, weather):
    """Nearest UTC hour ending, within 30 min; no fabricated pollution or weather."""
    left = observations[["datetime_utc", "pm25"]].sort_values("datetime_utc")
    right = weather.sort_values("weather_time")
    matched = pd.merge_asof(left, right, left_on="datetime_utc", right_on="weather_time",
                            direction="nearest", tolerance=pd.Timedelta(minutes=30))
    matched = matched.dropna(subset=["weather_time"]).copy()
    matched["offset_minutes"] = (matched["datetime_utc"] - matched["weather_time"]).abs().dt.total_seconds() / 60
    # A weather hour is used only once, preferring the closest observation.
    matched = matched.sort_values(["offset_minutes", "datetime_utc"]).drop_duplicates("weather_time")
    matched = matched.sort_values("datetime_utc").reset_index(drop=True)
    matched["datetime_ist"] = matched["datetime_utc"].dt.tz_convert(IST)
    return matched

def recent_correlation(frame, col):
    valid = frame[["pm25", col]].dropna()
    # Two pairs always give +/-1; require at least three and nonconstant inputs.
    if len(valid) < 3 or valid["pm25"].nunique() < 2 or valid[col].nunique() < 2:
        return float("nan"), len(valid)
    return valid["pm25"].corr(valid[col]), len(valid)

def render_recent_weather_analysis():
    st.caption("OpenAQ measured PM2.5 + Open-Meteo recent modelled weather · New Delhi · hourly analysis")
    days = st.radio("Time period", [0, 7, 15, 30, 90], format_func=lambda d: "Today" if d == 0 else f"{d} days",
                    horizontal=True, index=1, key="weather_correlation_days")
    st.caption("Today = midnight IST to retrieval time. Other periods are rolling 24-hour days. No future observations are included.")
    if st.button("Refresh weather correlations", key="refresh_weather_correlation"):
        fetch_recent_openaq.clear()
        fetch_recent_weather.clear()
        latest_openaq_sensor_time.clear()
    key = openaq_api_key()
    if not key:
        st.warning("Add OPENAQ_API_KEY to Streamlit secrets to enable recent correlations. Saved pollution observations remain available in Explore PM2.5.")
        return
    try:
        with st.spinner("Matching recent PM2.5 and weather data..."):
            obs, start, end, _ = fetch_recent_openaq(days, key)
            st.caption(f"OpenAQ last retrieved: {retrieved_label(obs)}")
            if obs.empty:
                st.warning("No valid sensor observations in this period. Try a longer window. Missing data is not zero pollution.")
                try:
                    last = latest_openaq_sensor_time(key)
                    if pd.notna(last):
                        st.caption(f"Sensor metadata last reported: {last.tz_convert(IST):%d %b %Y, %H:%M} IST")
                except Exception:
                    pass
                return
            weather = fetch_recent_weather(start, end)
            matched = match_recent_weather(obs, weather)
        st.caption(f"Open-Meteo weather last retrieved: {retrieved_label(weather)} · Latest matched weather time: {matched['weather_time'].max().tz_convert(IST).strftime('%d %b %Y %H:%M') if not matched.empty else 'Unavailable'} IST")
        st.caption(f"Window: {start.tz_convert(IST):%d %b %Y %H:%M} to {end.tz_convert(IST):%d %b %Y %H:%M} IST · 15-minute cache")
        st.caption(f"Latest valid PM2.5 hour ending: {obs['datetime_ist'].max():%d %b %Y %H:%M} IST · {len(matched):,}/{len(obs):,} observations matched to weather timestamps.")
        if end - obs["datetime_utc"].max() > pd.Timedelta(hours=24):
            st.warning("Latest valid PM2.5 observation is older than 24 hours. These are recent available records, not necessarily current conditions.")
        if matched.empty:
            st.warning("No matching weather and PM2.5 timestamps in this period.")
            return
        st.caption(f"Matched nearest hourly weather time within 30 minutes (maximum offset {matched['offset_minutes'].max():g} min). Weather precipitation is the preceding-hour total; intervals may differ by the reported offset.")
        cols = st.columns(4)
        rows = []
        for tile, (label, (col, color)) in zip(cols, WEATHER_CORRELATION_LABELS.items()):
            corr, count = recent_correlation(matched, col)
            with tile:
                st.metric(label, f"{corr:+.3f}" if pd.notna(corr) else "N/A")
                st.caption(f"{count:,} pairs · {correlation_description(corr)}")
            rows.append({"Weather parameter": label, "Pearson r": corr, "Matched pairs": count,
                         "Interpretation": correlation_description(corr)})
        st.caption("Pearson r uses paired hourly values, not the chart's visual slope. Constant values (such as zero rainfall) or fewer than three pairs produce N/A. Small or incomplete samples may be unreliable; correlation does not establish causation.")
        view = st.radio("Graph type", ["Time-series comparison", "Correlation scatter plots"], horizontal=True, key="recent_weather_graph_type")
        graph_cols = st.columns(2)
        for i, (label, (col, color)) in enumerate(WEATHER_CORRELATION_LABELS.items()):
            valid = matched.dropna(subset=[col, "pm25"])
            with graph_cols[i % 2]:
                st.markdown(f"**{label} vs PM2.5**")
                if valid.empty:
                    st.info("No valid pairs for this variable.")
                    continue
                fig, ax = new_plot((7.2, 3.7))
                if view == "Correlation scatter plots":
                    ax.scatter(valid[col], valid["pm25"], s=18, alpha=.48, color=color, edgecolors="none")
                    ax.set_xlabel(label)
                    ax.set_ylabel("PM2.5 (µg/m³)")
                    style_axis(ax)
                else:
                    series = valid.set_index("datetime_ist")
                    plot_segments(ax, series["pm25"], "#263d4d", linewidth=1.4, label="PM2.5")
                    ax.set_ylabel("PM2.5 (µg/m³)")
                    ax.set_xlabel("Hour ending (IST)")
                    style_axis(ax)
                    other = ax.twinx()
                    other.patch.set_visible(False)
                    other.grid(False)
                    plot_segments(other, series[col], color, linewidth=1.2, label=label)
                    other.set_ylabel(label, color=color)
                    other.tick_params(axis="y", colors=color, labelsize=8)
                    other.spines["top"].set_visible(False)
                    other.spines["left"].set_visible(False)
                    other.spines["right"].set_color(color)
                    locator = mdates.AutoDateLocator(tz=IST, minticks=3, maxticks=6)
                    ax.xaxis.set_major_locator(locator)
                    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz=IST))
                    ax.set_xlim(start.tz_convert(IST), end.tz_convert(IST))
                    h1, l1 = ax.get_legend_handles_labels()
                    h2, l2 = other.get_legend_handles_labels()
                    ax.legend(h1 + h2, l1 + l2, loc="best", fontsize=8, frameon=False)
                show_plot(fig, ax, style=False)
                r, count = recent_correlation(matched, col)
                st.caption(f"{correlation_description(r)} ({count:,} paired hours). " + ("Each dot is a matched hourly pair." if view == "Correlation scatter plots" else "Lines compare measured PM2.5 with modelled weather over time."))
        st.caption("Line gaps are missing paired hours. Dual-axis graphs use separate units and scales; use Pearson r and scatter plots to assess relationships.")
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
        export = matched[["datetime_ist", "weather_time", "offset_minutes", "pm25", *WEATHER_FIELDS]].copy()
        with st.expander("View matched hourly data"):
            st.dataframe(export.tail(100), hide_index=True, width="stretch")
        csv_download(export, "Download matched weather and PM2.5 data (CSV)", "airaware_recent_weather_pm25.csv", key="download_recent_weather_pairs")
    except HTTPError as exc:
        if exc.code in (401, 403):
            st.error("API access rejected. Check the OpenAQ key and account permissions.")
        elif exc.code == 429:
            st.warning("API rate limit reached. Try again later rather than repeatedly refreshing.")
        else:
            st.error(f"Recent analysis request failed (HTTP {exc.code}). Try refreshing later.")
    except Exception:
        LOGGER.exception("Recent weather correlation unavailable")
        st.warning("Recent weather correlation could not be retrieved or processed. Try another period or refresh later.")

with weather_tab:
    st.subheader("Live weather conditions — New Delhi")
    st.caption("Current modelled estimates from the Open-Meteo Weather Forecast API, not on-site sensor measurements.")
    if st.button("Refresh live weather", key="refresh_current_weather"):
        fetch_current_weather.clear()
    try:
        with st.spinner("Retrieving current weather..."):
            weather_now, weather_valid, weather_interval, weather_fetched = fetch_current_weather()
        st.caption(f"Provider valid time: {weather_valid:%d %b %Y, %I:%M %p} IST · Retrieved: {weather_fetched.astimezone(IST):%d %b %Y, %I:%M %p} IST · 15-minute cache")
        if abs(pd.Timestamp(weather_fetched) - weather_valid) > pd.Timedelta(hours=2):
            st.warning("The weather estimate's valid time differs from retrieval time by more than two hours. Check its timestamp before using it.")
        rainfall_note = f"Total over preceding {weather_interval / 60:g} minutes." if weather_interval > 0 else "Provider reporting interval unavailable."
        weather_cards = [
            ("🌡️ Temperature", "°C", 1, "Influences atmospheric mixing."),
            ("💧 Humidity", "%", 0, "Can affect particle growth."),
            ("🌧️ Precipitation", "mm", 1, rainfall_note),
            ("💨 Wind speed", "km/h", 1, "Can disperse airborne pollutants."),
        ]
        for tile, field, (label, unit, digits, note) in zip(st.columns(4), WEATHER_FIELDS, weather_cards):
            with tile:
                st.metric(label, weather_metric(weather_now[field], unit, digits))
                st.caption(note)
        if any(pd.isna(v) for v in weather_now.values()):
            st.info("Some weather variables are unavailable from the provider.")
    except Exception:
        LOGGER.exception("Current weather unavailable")
        st.warning("Live weather is temporarily unavailable. Refresh to retry; recent correlation analysis is available below if its data sources respond.")
    st.caption("Weather provides context for air pollution, but these current estimates are not inputs to a new prediction by AirAware's trained model.")
    st.divider()
    st.subheader("Weather & pollution relationships")
    render_recent_weather_analysis()

with model_tab:
    st.subheader("One-hour-ahead forecasting experiments")
    st.caption("Historical model evaluation — independent of the Open-Meteo 24-hour forecast.")
    st.markdown("**Chronological 80/20 holdout (documented experiment)**")
    metrics([("Processed examples", "1,520"), ("Training (80%)", "1,216"), ("Testing (20%)", "304")])
    st.caption("Earlier observations train the models; later observations evaluate them. Horizon: 1 hour. Source: MODEL_EVALUATION.md.")
    with st.expander("How were the models trained and evaluated?"):
        st.write("Supervised regression predicts next-hour PM2.5. Inputs include current and previous-hour PM2.5, the trailing three-hour mean, weather and time features. Persistence predicts that the next-hour concentration equals the current reading.")
        st.write("MAE is the average absolute error. RMSE penalizes larger errors more strongly. Both use µg/m³; lower is better. These are not percentage accuracy scores.")
    actual_col = "target_pm25_next_hour"
    model_cols = {"Persistence baseline": "baseline_prediction", "Random Forest — all features": "random_forest_prediction"}
    needed = [actual_col] + list(model_cols.values())
    metric_df = None
    if not all(col in predictions.columns for col in needed):
        st.warning("The saved prediction file is missing expected columns.")
    else:
        valid_pred = predictions[needed].apply(pd.to_numeric, errors="coerce").dropna()
        valid_pred = valid_pred[valid_pred.apply(lambda col: col.map(math.isfinite)).all(axis=1)]
        if not valid_pred.empty:
            rows = []
            for name, col in model_cols.items():
                error = valid_pred[actual_col] - valid_pred[col]
                rows.append((name, error.abs().mean(), (error.pow(2).mean()) ** .5))
            metric_df = pd.DataFrame(rows, columns=["Model", "MAE (µg/m³)", "RMSE (µg/m³)"]).set_index("Model")
            st.markdown("**Recalculated from saved predictions**")
            st.caption(f"Common valid test examples: {len(valid_pred):,}")
            st.dataframe(metric_df.round(3), width="stretch")
        else:
            st.warning("No valid saved predictions to evaluate.")
    try:
        documented = report_comparison()
    except (OSError, UnicodeError):
        documented = None
    if documented is not None:
        st.markdown("**Complete documented model comparison — 304 examples**")
        st.caption("Read from MODEL_EVALUATION.md; additional models are not retrained by this dashboard.")
        st.dataframe(documented.round(3), width="stretch")
        fig, ax = new_plot((10, 4.2))
        documented.iloc[::-1].plot(kind="barh", ax=ax, color=["#087f73", "#91c9bf"], width=.7)
        ax.set_xlabel("Error (µg/m³) — lower is better")
        ax.set_ylabel("")
        show_plot(fig, ax)
        st.caption("Shorter bars mean lower prediction errors on the same 304 historical test examples; they do not measure live forecast accuracy.")
        best = documented["MAE (µg/m³)"].idxmin()
        st.success(f"Best documented MAE: {best} ({documented.loc[best, 'MAE (µg/m³)']:.3f} µg/m³).")
        st.info("In this experiment, persistence outperformed the tested ML models. Weather and time features did not improve the full Random Forest over its history-only variant. This finding is specific to the evaluated dataset.")
    else:
        st.info("Full comparison is available in the linked evaluation report. Keep MODEL_EVALUATION.md in the project root to display it here.")
    if {"feature", "importance"}.issubset(importance.columns):
        with st.expander("What inputs did Random Forest use most?"):
            top = importance.copy()
            top["importance"] = pd.to_numeric(top["importance"], errors="coerce")
            top = top.dropna(subset=["importance"]).nlargest(8, "importance").sort_values("importance")
            if not top.empty:
                fig, ax = plt.subplots(figsize=(8, 3.5), dpi=110)
                ax.barh(top["feature"], top["importance"], color="#087f73")
                ax.set_xlabel("Relative feature importance")
                show_plot(fig, ax)
            st.caption("Longer bars indicate greater relative importance to the fitted Random Forest, not proof of causation.")
    st.markdown(f"[Read the complete research report]({REPORT_URL})")
    st.caption("Other experiments use different test sample sizes; their results are not directly comparable. A future independent test is still needed.")

def recent_quality_stats(obs, start, end):
    """Count completed one-hour slots across the entire requested window."""
    times = obs["datetime_utc"].sort_values()
    expected = max(0, int((end - start) // pd.Timedelta(hours=1)))
    slots = ((times - start) / pd.Timedelta(hours=1)).map(math.ceil)
    occupied = slots[slots.between(1, expected)].nunique()
    coverage = occupied / expected if expected else None
    gap = times.diff().dt.total_seconds().div(3600).max()
    return expected, occupied, coverage, gap


def render_recent_quality():
    st.subheader("Recent data quality — New Delhi")
    st.caption(f"OpenAQ API v3 · Sensor {OPENAQ_SENSOR_ID} · Measured hourly PM2.5")
    days = st.radio("Time period", [0, 7, 15, 30, 90], index=1, horizontal=True,
                    format_func=lambda d: "Today" if d == 0 else f"{d} days", key="quality_days")
    if st.button("Refresh data quality", key="refresh_quality"):
        fetch_recent_openaq.clear()
        latest_openaq_sensor_time.clear()
    key = openaq_api_key()
    if not key:
        st.warning("Configure OPENAQ_API_KEY in Streamlit secrets to view recent data quality.")
        return
    try:
        with st.spinner("Checking recent sensor observations..."):
            obs, start, end, received = fetch_recent_openaq(days, key)
        expected, occupied, coverage, gap = recent_quality_stats(obs, start, end)
        st.caption(f"Last retrieved: {retrieved_label(obs)} · Window: {start.tz_convert(IST):%d %b %Y %H:%M} – {end.tz_convert(IST):%d %b %Y %H:%M} IST · 15-minute cache")
        metrics([("Valid readings", f"{len(obs):,}"),
                 ("Hourly coverage", f"{coverage:.1%}" if coverage is not None else "N/A"),
                 ("Missing hourly slots", f"{expected - occupied:,}"),
                 ("Largest interval", f"{gap:.1f} h" if pd.notna(gap) else "Unavailable")])
        if coverage is not None:
            st.progress(float(coverage))
        st.caption(f"{occupied:,} of {expected:,} completed hourly slots contain valid readings. Slots are counted from the selected window start; the unfinished final slot is excluded. Largest interval measures gaps between observations, not the window boundaries.")
        st.caption(f"{received - len(obs):,} returned rows excluded by validation or deduplication.")
        if obs.empty:
            st.warning("No valid observations in this period. Missing data is not zero pollution. Try a longer window.")
            try:
                last = latest_openaq_sensor_time(key)
                if pd.notna(last):
                    st.caption(f"Sensor metadata last reported: {last.tz_convert(IST):%d %b %Y %H:%M} IST")
            except (HTTPError, URLError, ValueError, TimeoutError):
                st.caption("Sensor metadata is temporarily unavailable.")
        else:
            last = obs.iloc[-1]
            st.caption(f"Latest valid observation: {last['datetime_ist']:%d %b %Y %H:%M} IST")
            if end - last["datetime_utc"] > pd.Timedelta(hours=24):
                st.warning("Latest observation is older than 24 hours. The sensor may be delayed or inactive.")
            st.markdown("**Latest available observations**")
            recent = obs.tail(15).iloc[::-1][["datetime_ist", "pm25"]].copy()
            recent["datetime_ist"] = recent["datetime_ist"].dt.strftime("%d %b %Y %H:%M IST")
            st.dataframe(recent.rename(columns={"datetime_ist": "Hour ending (IST)", "pm25": "PM2.5 (µg/m³)"}), width="stretch", hide_index=True)
        st.caption("Coverage describes data availability for one sensor, not measurement accuracy or ML accuracy. The original research dataset and model evaluation are unchanged.")
    except HTTPError as exc:
        if exc.code in (401, 403):
            st.error("OpenAQ rejected the API credentials. Check your API key and permissions.")
        elif exc.code == 429:
            st.warning("OpenAQ rate limit reached. Try again later.")
        else:
            st.error(f"OpenAQ request failed (HTTP {exc.code}). Recent quality is unavailable.")
    except Exception:
        LOGGER.exception("Recent data quality unavailable")
        st.warning("Recent data quality could not be retrieved or calculated. Refresh later.")


with quality_tab:
    render_recent_quality()

# External atmospheric-model forecast, not the locally evaluated Random Forest.

with live_tab:
    st.subheader("Live PM2.5 forecast — New Delhi")
    st.caption("Source: Open-Meteo Air Quality API · Modelled estimates, not live sensor measurements.")
    if st.button("Refresh live forecast", key="refresh_live_forecast", type="primary"):
        fetch_live_air_quality.clear()
    try:
        with st.spinner("Retrieving the latest available forecast..."):
            payload = fetch_live_air_quality()
            current_value, current_time, fetched, future = prepare_live_forecast(payload)
        st.caption(f"Data retrieved: {fetched.tz_convert(IST):%d %b %Y, %I:%M %p} IST · 15-minute cache · {len(future)}/24 future hourly values available.")
        if pd.notna(current_time) and fetched - current_time > pd.Timedelta(hours=2):
            st.warning("The provider's current estimate is more than two hours older than retrieval time.")
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Current modelled PM2.5", f"{current_value:.1f} µg/m³" if pd.notna(current_value) else "Unavailable")
            if pd.notna(current_time):
                st.caption(f"Provider valid time: {current_time:%d %b %Y, %I:%M %p} IST")
        with m2:
            st.metric("Next 24h mean (available hours)", f"{future['pm2_5'].mean():.1f} µg/m³" if not future.empty else "Unavailable")
        with m3:
            if not future.empty:
                peak = future.loc[future["pm2_5"].idxmax()]
                st.metric("Next 24h peak (available hours)", f"{peak['pm2_5']:.1f} µg/m³")
                st.caption(f"{peak['time']:%d %b, %I:%M %p} IST")
            else:
                st.metric("Next 24h peak", "Unavailable")
        complete = len(future) == 24 and future["time"].diff().dropna().eq(pd.Timedelta(hours=1)).all()
        forecast_mean = future["pm2_5"].mean() if complete else float("nan")
        status = get_pm25_status(forecast_mean)
        render_air_quality_card(status, forecast_mean)
        if st.checkbox("Enable in-app pollution alerts", value=True, key="pollution_alerts"):
            pollution_alert(status, forecast_mean)
        st.caption("Alerts use a complete modelled 24-hour forecast and appear only during dashboard execution; not official alerts or background notifications.")
        if not future.empty:
            if len(future) < 24:
                st.warning("Some hourly forecasts are unavailable. Mean and peak use only the available values.")
            st.markdown("### Hourly forecast for the next 24 hours")
            fig, ax = new_plot((11, 4.2))
            plot_segments(ax, future.set_index("time")["pm2_5"], "#536572", linewidth=1.5)
            ax.scatter(future["time"], future["pm2_5"], color="#087f73", s=35, zorder=3)
            low = future.loc[future["pm2_5"].idxmin()]
            ax.scatter([low["time"]], [low["pm2_5"]], color="#2eaf57", s=85, zorder=4, label="Lowest forecast")
            ax.scatter([peak["time"]], [peak["pm2_5"]], color="#e53935", s=85, zorder=4, label="Highest forecast")
            ax.legend(frameon=False)
            lo, hi = st.columns(2)
            lo.metric("Lowest forecast hour", f"{low['pm2_5']:.1f} µg/m³")
            lo.caption(f"{low['time']:%d %b, %I:%M %p} IST")
            hi.metric("Highest forecast hour", f"{peak['pm2_5']:.1f} µg/m³")
            hi.caption(f"{peak['time']:%d %b, %I:%M %p} IST")
            ax.set_ylabel("Forecast PM2.5 (µg/m³)")
            ax.set_xlabel("Time (IST)")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %H:%M", tz=IST))
            show_plot(fig, ax, rotate=True)
            st.caption("The line shows modelled future PM2.5. Green and red markers identify the relative minimum and maximum, not safe hours or hourly AQI categories.")
            display = future.rename(columns={"time": "Forecast time (IST)", "pm2_5": "Forecast PM2.5 (µg/m³)"})
            with st.expander("View hourly forecast values"):
                st.dataframe(display, width="stretch", hide_index=True)
                csv_download(display, "Download forecast (CSV)", "airaware_live_forecast.csv")
            # Do not repeat an identical upsert on every widget rerun.
            snapshot_id = fetched.isoformat()
            if st.session_state.get("saved_forecast_snapshot") == snapshot_id:
                st.caption("Forecast snapshot recorded in Supabase for this retrieval.")
            else:
                try:
                    saved = save_forecast_snapshots(future, fetched)
                    st.session_state["saved_forecast_snapshot"] = snapshot_id
                    st.caption(f"Forecast tracking: {saved} hourly values saved or updated in Supabase.")
                except Exception:
                    LOGGER.exception("Forecast snapshot storage failed")
                    st.warning("The forecast is available, but snapshot storage is temporarily unavailable.")
        else:
            st.warning("No valid future forecast values are available in the next 24 hours. Try refreshing later.")
    except Exception:
        LOGGER.exception("Open-Meteo forecast unavailable")
        st.error("Unable to display the live forecast. Please refresh or try again later. Historical analysis remains available.")
    st.caption("Forecasts come from Open-Meteo, not the locally evaluated machine-learning model. This educational tool is not an official air-quality alert or medical advisory.")

with st.expander("Project architecture — how AirAware works"):
    st.markdown("""
<style>.aa-flow{display:flex;gap:.6rem;flex-wrap:wrap;justify-content:center}.aa-node{flex:1 1 180px;text-align:center;padding:.8rem;border:1px solid #dbe7e4;border-radius:12px;background:#fff;color:#163942}.aa-arrow{text-align:center;color:#087f73;font-size:1.4rem;font-weight:bold}.aa-out{background:#103b43;color:#fff}</style>
<div class="aa-flow"><div class="aa-node"><b>OpenAQ API</b><br>Measured PM2.5</div><div class="aa-node"><b>Open-Meteo Weather</b><br>Modelled weather</div><div class="aa-node"><b>Open-Meteo Air Quality</b><br>External PM2.5 forecasts</div></div>
<div class="aa-arrow">↓</div>
<div class="aa-node"><b>Python + Pandas</b><br>Validation · cleaning · time matching</div>
<div class="aa-arrow">↓</div>
<div class="aa-flow"><div class="aa-node"><b>Recent observations + weather</b><br>Explore · correlation · coverage</div><div class="aa-node"><b>Saved historical data</b><br>Offline ML experiments → saved metrics</div><div class="aa-node"><b>External forecast</b><br>24-hour category · alerts · Supabase snapshots</div></div>
<div class="aa-arrow">↓</div>
<div class="aa-node aa-out"><b>Streamlit + Matplotlib</b><br>Interactive dashboard · graphs · CSV exports</div>
""", unsafe_allow_html=True)
    st.caption("GitHub stores the source code for deployment. Historical ML experiments are separate from external live forecasts.")

st.markdown("---")
st.caption("AirAware · New Delhi · Historical analysis + Open-Meteo forecasts · Student research prototype")

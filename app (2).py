"""
SOLARSENSE PAKISTAN — AI-Powered Solar Irradiance Estimation & Future Forecasting Platform
Single-file Streamlit application.

Reuses (never retrains) the original project outputs on Google Drive:
  Stage 2  run_20261219_221337  — processed station series, feature config, training clock, climatology
  Stage 3A run_20261220_101134  — Track A current-estimation model XGB__weather__standard (41 features)
  Stage 3B run_20261220_125142  — Track B forecasting models XGB__{h10min,h1h,h3h}__{standard,strict}
Live weather: Open-Meteo (no API key).

Run (Colab):  streamlit run app.py   — see the Colab commands that came with this file.
Set SOLARSENSE_ROOT to override the project folder.
"""
import os, json, time, math, warnings, importlib.metadata as md
import numpy as np
import pandas as pd
import requests
import joblib
import pyarrow.parquet as pq
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")
st.set_page_config(page_title="SolarSense Pakistan", page_icon="☀️", layout="wide", initial_sidebar_state="auto")

PROJECT_ROOT = os.environ.get("SOLARSENSE_ROOT", "/content/drive/MyDrive/solarsense-pakistan")
RUNS = {"stage2": "run_20261219_221337", "stage3a": "run_20261220_101134", "stage3b": "run_20261220_125142"}
STATIONS = ["Bahawalpur", "Hyderabad", "Islamabad", "Karachi", "Khuzdar", "Lahore", "Multan", "Peshawar", "Quetta"]
PRESSURE_EXCLUDED = ["Lahore"]           # Stage 2 decision: Lahore pressure is NaN in training
SOILING_RISK = ["Quetta"]                # excluded from the STRICT population / strict models
HORIZONS = {"h10min": 1, "h1h": 6, "h3h": 18}
HLAB = {"h10min": "+10 min", "h1h": "+1 hour", "h3h": "+3 hours"}

# ---------------------------------------------------------------- design tokens
NAVY, NAVY2, SURF = "#070f1f", "#0d1a33", "#101c33"
YELLOW, ORANGE, BLUE, WHITE, MUTED = "#ffc23d", "#ff7a45", "#5aa9ff", "#e9eef7", "#94a3bf"
GRID = "rgba(148,163,191,0.14)"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;700;800&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }}
.stApp {{ background: radial-gradient(1200px 600px at 85% -10%, rgba(255,194,61,.16), transparent 60%),
                     radial-gradient(900px 500px at -10% 20%, rgba(90,169,255,.12), transparent 60%),
                     linear-gradient(180deg, {NAVY} 0%, {NAVY2} 100%); color: {WHITE}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: rgba(7,15,31,.92); border-right: 1px solid rgba(255,255,255,.06); }}
[data-testid="stSidebar"] * {{ color: {WHITE}; }}
h1, h2, h3, h4 {{ font-family: 'Plus Jakarta Sans', 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif !important; color: {WHITE} !important; letter-spacing: -.01em; }}
p, li, label, .stMarkdown {{ color: {WHITE}; }}
.block-container {{ padding-top: 1.6rem; max-width: 1280px; }}
.glass {{ background: rgba(255,255,255,.055); border: 1px solid rgba(255,255,255,.10); border-radius: 20px;
          padding: 18px 20px; box-shadow: 0 10px 30px rgba(0,0,0,.25); backdrop-filter: blur(14px); margin-bottom: 14px;
          transition: transform .18s ease, border-color .18s ease, box-shadow .18s ease; height: 100%; }}
.glass:hover {{ transform: translateY(-3px); border-color: rgba(255,194,61,.45); box-shadow: 0 14px 34px rgba(0,0,0,.35); }}
.hero {{ margin-bottom: 18px; border-radius: 26px; padding: 30px 32px; position: relative; overflow: hidden;
         background: linear-gradient(125deg, rgba(255,194,61,.20), rgba(255,122,69,.12) 40%, rgba(90,169,255,.10));
         border: 1px solid rgba(255,255,255,.12); }}
.hero h1 {{ font-size: 2.5rem; margin: 0; font-weight: 800; }}
.hero .sub {{ color: #cdd6e6; font-size: 1.05rem; margin-top: 6px; }}
.kicker {{ color: {YELLOW}; font-weight: 600; letter-spacing: .14em; font-size: .75rem; text-transform: uppercase; }}
.label {{ color: {MUTED}; font-size: .82rem; font-weight: 500; }}
.value {{ font-family: 'Plus Jakarta Sans', 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; font-size: 2rem; font-weight: 800; color: {WHITE}; line-height: 1.15; }}
.value small {{ font-size: .95rem; color: {MUTED}; font-weight: 600; }}
.note {{ color: {MUTED}; font-size: .8rem; }}
.pill {{ display: inline-block; padding: 4px 12px; border-radius: 999px; font-size: .78rem; font-weight: 600;
         background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.14); margin: 2px 6px 2px 0; }}
.pill.ok {{ background: rgba(0,184,148,.16); border-color: rgba(0,184,148,.5); }}
.pill.warn {{ background: rgba(255,122,69,.16); border-color: rgba(255,122,69,.55); }}
.pill.sun {{ background: rgba(255,194,61,.18); border-color: rgba(255,194,61,.6); }}
.bar {{ height: 8px; border-radius: 99px; background: rgba(255,255,255,.08); overflow: hidden; margin-top: 10px; }}
.bar > div {{ height: 100%; border-radius: 99px; }}
.sec {{ display: flex; align-items: center; gap: 12px; margin: 26px 0 12px; }}
.sec h2 {{ margin: 0; font-size: 1.45rem; }}
.sec .line {{ flex: 1; height: 1px; background: linear-gradient(90deg, rgba(255,194,61,.6), transparent); }}
.fc {{ text-align: center; }}
.fc .h {{ font-family: 'Plus Jakarta Sans', system-ui, sans-serif; font-weight: 800; color: {YELLOW}; font-size: 1.1rem; }}
.warnbox {{ background: rgba(255,122,69,.12); border: 1px solid rgba(255,122,69,.45); border-radius: 14px; padding: 12px 16px; }}
div.stButton > button {{ width: 100%; border-radius: 16px; border: 1px solid rgba(255,255,255,.14); background: rgba(255,255,255,.05);
                         color: {WHITE}; padding: 14px 8px; font-weight: 600; transition: all .15s ease; }}
div.stButton > button:hover {{ border-color: {YELLOW}; color: {YELLOW}; transform: translateY(-2px); }}
div.stButton > button[kind="primary"] {{ background: linear-gradient(120deg, {YELLOW}, {ORANGE}); color: #1b1200; border: none; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 20px; }}
[data-baseweb="select"] > div {{ background: rgba(255,255,255,.06) !important; border: 1px solid rgba(255,255,255,.16) !important; border-radius: 12px !important; color: {WHITE} !important; }}
[data-baseweb="select"] * {{ color: {WHITE} !important; }}
[data-baseweb="popover"] li {{ color: {WHITE}; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-color: rgba(255,255,255,.12) !important; background: rgba(255,255,255,.04); border-radius: 20px !important; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{ padding: 6px 8px; border-radius: 10px; transition: background .15s; }}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: rgba(255,194,61,.10); }}
[data-testid="stMetricValue"] {{ color: {WHITE}; }}
.stDataFrame {{ border-radius: 14px; overflow: hidden; }}
@media (max-width: 760px) {{ .hero h1 {{ font-size: 1.7rem; }} .value {{ font-size: 1.55rem; }} .hero {{ padding: 22px; }} }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------- inline SVG illustrations (drawn here, no external assets)
def svg_sun(intensity=1.0, size=88):
    i = max(0.08, min(1.0, intensity)); rays = "".join(
        f"<line x1='50' y1='{12 - 4*i:.1f}' x2='50' y2='{22 - 2*i:.1f}' stroke='{YELLOW}' stroke-width='5' stroke-linecap='round' "
        f"transform='rotate({a} 50 50)' opacity='{0.35 + 0.65*i:.2f}'/>" for a in range(0, 360, 45))
    return (f"<svg width='{size}' height='{size}' viewBox='0 0 100 100'><defs><radialGradient id='sg'>"
            f"<stop offset='0%' stop-color='#fff6cf'/><stop offset='55%' stop-color='{YELLOW}'/><stop offset='100%' stop-color='{ORANGE}'/>"
            f"</radialGradient></defs><circle cx='50' cy='50' r='{18 + 12*i:.1f}' fill='{YELLOW}' opacity='{0.12 + 0.2*i:.2f}'/>"
            f"{rays}<circle cx='50' cy='50' r='{14 + 8*i:.1f}' fill='url(#sg)'/></svg>")

def svg_moon(size=88):
    return (f"<svg width='{size}' height='{size}' viewBox='0 0 100 100'><circle cx='50' cy='50' r='30' fill='#c9d6ff' opacity='.12'/>"
            "<path d='M60 22a28 28 0 1 0 18 46A24 24 0 1 1 60 22z' fill='#dfe7ff'/>"
            "<circle cx='26' cy='26' r='2' fill='#fff'/><circle cx='80' cy='30' r='1.6' fill='#fff'/><circle cx='22' cy='70' r='1.4' fill='#fff'/></svg>")

def svg_cloud(cover, size=64):
    sun = svg_sun(max(0.1, 1 - cover/100), size).replace(f"width='{size}' height='{size}' viewBox='0 0 100 100'>", "") if cover < 85 else ""
    cl = (f"<g opacity='{0.4 + 0.6*min(cover, 100)/100:.2f}'><ellipse cx='58' cy='66' rx='30' ry='16' fill='#dbe6f7'/>"
          "<circle cx='44' cy='58' r='16' fill='#e9eef7'/><circle cx='64' cy='52' r='19' fill='#e9eef7'/></g>") if cover >= 10 else ""
    inner = sun.replace("</svg>", "") if sun else ""
    return f"<svg width='{size}' height='{size}' viewBox='0 0 100 100'>{inner}{cl}</svg>"

def svg_icon(kind, size=56):
    c = {"drop": BLUE, "wind": "#9fd3ff", "gauge": "#b9a3ff", "rain": BLUE, "snow": "#bfe3ff"}.get(kind, WHITE)
    body = {
        "drop": f"<path d='M50 12C38 32 26 46 26 62a24 24 0 0 0 48 0c0-16-12-30-24-50z' fill='{c}'/><ellipse cx='42' cy='62' rx='5' ry='9' fill='#fff' opacity='.45'/>",
        "wind": f"<g fill='none' stroke='{c}' stroke-width='6' stroke-linecap='round'><path d='M14 38h48a12 12 0 1 0-12-12'/>"
                f"<path d='M14 56h62a12 12 0 1 1-12 12'/><path d='M14 74h30'/></g>",
        "gauge": f"<path d='M16 66a34 34 0 0 1 68 0' fill='none' stroke='{c}' stroke-width='8' stroke-linecap='round'/>"
                 f"<line x1='50' y1='66' x2='68' y2='40' stroke='{WHITE}' stroke-width='5' stroke-linecap='round'/><circle cx='50' cy='66' r='6' fill='{WHITE}'/>",
        "rain": f"<ellipse cx='54' cy='40' rx='30' ry='15' fill='#dbe6f7'/><circle cx='40' cy='34' r='14' fill='#e9eef7'/>"
                f"<g stroke='{c}' stroke-width='5' stroke-linecap='round'><line x1='34' y1='62' x2='28' y2='78'/><line x1='52' y1='62' x2='46' y2='80'/><line x1='70' y1='62' x2='64' y2='78'/></g>",
        "snow": f"<g stroke='{c}' stroke-width='6' stroke-linecap='round'><line x1='50' y1='14' x2='50' y2='86'/><line x1='19' y1='32' x2='81' y2='68'/>"
                f"<line x1='19' y1='68' x2='81' y2='32'/></g><circle cx='50' cy='50' r='8' fill='{c}'/>",
        "therm": f"<rect x='42' y='12' width='16' height='52' rx='8' fill='none' stroke='{WHITE}' stroke-width='5'/>"
                 f"<circle cx='50' cy='72' r='14' fill='{ORANGE}'/><rect x='46' y='34' width='8' height='36' fill='{ORANGE}'/>",
    }[kind]
    return f"<svg width='{size}' height='{size}' viewBox='0 0 100 100'>{body}</svg>"

def card(label, value, unit="", note="", icon="", bar=None, bar_color=YELLOW):
    b = f"<div class='bar'><div style='width:{max(0, min(100, bar)):.0f}%;background:{bar_color}'></div></div>" if bar is not None else ""
    return (f"<div class='glass'><div style='display:flex;justify-content:space-between;align-items:flex-start;gap:8px'>"
            f"<div><div class='label'>{label}</div><div class='value'>{value} <small>{unit}</small></div></div><div>{icon}</div></div>"
            f"{b}<div class='note' style='margin-top:8px'>{note}</div></div>")

def section(title, icon="☀️"):
    st.markdown(f"<div class='sec'><span style='font-size:1.4rem'>{icon}</span><h2>{title}</h2><div class='line'></div></div>", unsafe_allow_html=True)

def html(s): st.markdown(s, unsafe_allow_html=True)

def style_fig(fig, height=380, ytitle=None, xtitle=None):
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.025)",
                      font=dict(family="Inter, system-ui, -apple-system, Segoe UI, sans-serif", color=WHITE, size=12), margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
                      hoverlabel=dict(bgcolor=SURF, bordercolor=YELLOW, font=dict(color=WHITE, family="Inter")), hovermode="x unified")
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, title=xtitle)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, title=ytitle, rangemode="tozero")
    return fig

PCONF = {"displaylogo": False, "responsive": True, "displayModeBar": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}

# ================================================================ PROJECT LOADING (cached once per server)
def find_dir(name, must_contain=None, root=PROJECT_ROOT, maxdepth=4):
    for dirpath, dirnames, _ in os.walk(root):
        if os.path.relpath(dirpath, root).count(os.sep) >= maxdepth: dirnames[:] = []
        if os.path.basename(dirpath) == name and (must_contain is None or os.path.exists(os.path.join(dirpath, must_contain))):
            return dirpath
    return None

@st.cache_resource(show_spinner="Loading the original SolarSense models and project data …")
def load_core():
    if not os.path.isdir(PROJECT_ROOT):
        raise FileNotFoundError(f"Project folder not found: {PROJECT_ROOT}. Mount Google Drive in Colab before starting Streamlit.")
    s2 = find_dir(RUNS["stage2"], "feature_config.json")
    a = find_dir(RUNS["stage3a"], "trackA_current_estimation"); b = find_dir(RUNS["stage3b"], "trackB_future_forecasting")
    for n, p in [("Stage 2", s2), ("Stage 3A", a), ("Stage 3B", b)]:
        if not p: raise FileNotFoundError(f"{n} run folder not found under {PROJECT_ROOT}")
    a, b = os.path.join(a, "trackA_current_estimation"), os.path.join(b, "trackB_future_forecasting")
    card_a = json.load(open(os.path.join(a, "model_cards", "XGB__weather__standard.json")))
    need = card_a["versions"]["xgboost"]
    have = next((d.version for d in md.distributions() if (d.metadata["Name"] or "").lower() == "xgboost"), None)
    feats_a = json.load(open(os.path.join(a, "feature_sets_trackA.json")))["weather"]
    model_a = joblib.load(os.path.join(a, "models", "XGB__weather__standard.joblib"))
    if list(model_a.feature_names_in_) != feats_a: raise RuntimeError("Track A model feature names/order differ from feature_sets_trackA.json")
    models_b = {m: {h: joblib.load(os.path.join(b, "models", f"XGB__{h}__{m}.joblib")) for h in HORIZONS} for m in ("standard", "strict")}
    cfg = json.load(open(os.path.join(s2, "run_manifest.json"))).get("config", {})
    if cfg.get("UTC_OFFSET_USED") is None: raise RuntimeError("Stage 2 manifest lacks UTC_OFFSET_USED — training clock unknown.")
    meta = pd.read_csv(os.path.join(s2, "station_metadata_stage2.csv")).set_index("station")
    return {"S2": s2, "A": a, "B": b, "XGB_NEED": need, "XGB_HAVE": have, "FEATS_A": feats_a, "MODEL_A": model_a, "MODELS_B": models_b,
            "CLOCK": float(cfg["UTC_OFFSET_USED"]), "CONV": cfg.get("INTERVAL_CONVENTION", "end"), "META": meta,
            "METRICS_A": pd.read_csv(os.path.join(a, "metrics", "test_metrics_trackA.csv")),
            "METRICS_B": pd.read_csv(os.path.join(b, "metrics", "test_metrics_trackB.csv")),
            "CLIM_S2": pd.read_parquet(os.path.join(s2, "climatology_train_only_ANALYSIS_ONLY.parquet")),
            "ACLEAR_PARTS": {"standard": {}, "strict": {}}}

try:
    CORE = load_core()
except Exception as e:
    html(f"<div class='hero'><div class='kicker'>SolarSense Pakistan</div><h1>Project files not available</h1>"
         f"<div class='sub'>{type(e).__name__}: {e}</div></div>")
    st.stop()

S2_DIR, A_DIR, B_DIR = CORE["S2"], CORE["A"], CORE["B"]
FEATS_A, MODEL_A, MODELS_B = CORE["FEATS_A"], CORE["MODEL_A"], CORE["MODELS_B"]
CLOCK_OFFSET_H, CONVENTION, META = CORE["CLOCK"], CORE["CONV"], CORE["META"]
METRICS_A, METRICS_B, CLIM_S2 = CORE["METRICS_A"], CORE["METRICS_B"], CORE["CLIM_S2"]
VERIFIED = [s for s in STATIONS if bool(META.loc[s, "metadata_verified"]) and pd.notna(META.loc[s, "latitude"])]

# ---------------- Track B constants and feature builder — copied verbatim from the Stage 3B notebook
LAG_STEPS = [0, 1, 3, 6, 18]
KT_MIN_TOA = 50.0
DAYTIME_MIN_ELEVATION_DEG, DAYTIME_MIN_CLIM_GHI = 5.0, 10.0
S2_WEATHER_EXTRA = ['f_air_temperature', 'f_relative_humidity', 'f_wind_speed', 'f_wind_gust_unit_unconfirmed', 'f_wind_dir_sin',
                    'f_wind_dir_cos', 'f_barometric_pressure', 'f_dew_point', 'f_air_temperature_mean_1h', 'f_air_temperature_mean_3h',
                    'f_relative_humidity_mean_1h', 'f_relative_humidity_mean_3h', 'f_wind_speed_mean_1h', 'f_wind_speed_mean_3h',
                    'f_dew_point_mean_1h', 'f_dew_point_mean_3h', 'f_wind_gust_unit_unconfirmed_max_1h', 'f_air_temperature_chg_1h',
                    'f_relative_humidity_chg_1h', 'f_barometric_pressure_chg_3h', 'f_air_temperature_missing',
                    'f_relative_humidity_missing', 'f_wind_speed_missing', 'f_wind_gust_unit_unconfirmed_missing',
                    'f_barometric_pressure_missing', 'f_wind_dir_missing']
W_FEATS = [c for c in S2_WEATHER_EXTRA if "gust" not in c.lower()]
# >>> verbatim from Stage 3B
CU = CLIM_S2[CLIM_S2["usable"]]
CLIM_CELL = CU.set_index(["station", "month", "hour_of_day"])["ghi_mean"]
CLIM_HOUR = (CU.assign(w=CU["ghi_mean"]*CU["n"]).groupby(["station", "hour_of_day"])[["w", "n"]].sum()
             .pipe(lambda t: t["w"]/t["n"]))                                      # station × hour fallback
# <<< end verbatim
# >>> verbatim from Stage 3B
STEP = pd.Timedelta(minutes=10)
ST_FEATS = [f"station_{s}" for s in STATIONS]
TT_FEATS = ["tt_hour_sin", "tt_hour_cos", "tt_doy_sin", "tt_doy_cos", "tt_month", "tt_hour", "tt_cos_zenith", "tt_solar_elevation", "tt_toa"]
G_FEATS = [f"g_lag_{k*10}min" for k in LAG_STEPS] + ["g_mean_1h", "g_std_1h", "g_mean_3h", "g_std_3h", "g_day_ago_target",
                                                    "g_kt_issue", "g_kt_mean_1h", "g_smart_persistence"]
FEATURES_B = ST_FEATS + TT_FEATS + G_FEATS + W_FEATS
BASELINES = {"P1_persistence": "GHI(t0)", "P2_smart_persistence": "kt(t0)·TOA(t0+h) [verified only; train clearness if kt(t0) undefined]",
             "P3_clim_scaled_persistence": "GHI(t0)·clim(t0+h)/clim(t0); if clim(t0) < 50 W/m²: GHI(t0) + clim(t0+h) − clim(t0) "
                                           "(clim = train-only station×month×hour mean, linearly interpolated within the hour)",
             "P4_day_ago": "GHI(t0+h−24h)", "P5_climatology": "train-only climatology at t0+h"}
DETERMINISTIC_COLS = ["cos_zenith", "solar_elevation_deg", "toa_horizontal_wm2", "interval_mid", "month", "hour_of_day"]

def clim_lookup(station, month, hour):
    k3 = pd.MultiIndex.from_arrays([np.full(len(month), station), month.astype(int), hour.astype(int)])
    v = CLIM_CELL.reindex(k3).to_numpy(dtype=float, copy=True)
    fb = np.isnan(v)
    if fb.any():
        k2 = pd.MultiIndex.from_arrays([np.full(int(fb.sum()), station), hour[fb].astype(int)])
        v[fb] = CLIM_HOUR.reindex(k2).to_numpy(dtype=float)
    return v, CLIM_CELL.reindex(k3).to_numpy(dtype=float, copy=True)     # (with fallback, usable-cell only)

def clim_interp(station, month, minute_of_day):
    """Train-only climatology interpolated linearly between hour-cell centres (removes hour-boundary jumps)."""
    hf = minute_of_day / 60.0 - 0.5
    h0 = np.floor(hf).astype(int); w = hf - h0
    a, _ = clim_lookup(station, month, (h0 % 24).astype(float)); b, _ = clim_lookup(station, month, ((h0 + 1) % 24).astype(float))
    return (1 - w) * a + w * b

def build_station(df, station, mask, h, splits=None, filter_rows=True):
    grid = pd.date_range(df["timestamp"].iloc[0], df["timestamp"].iloc[-1], freq=STEP)
    d = df.set_index("timestamp").reindex(grid)
    present = d["station"].notna().to_numpy()
    elig = d[f"mask_{mask}"].eq(True).fillna(False).astype(bool)      # works for bool and nullable-boolean masks
    g = d["ghi_pyr"].where(elig)                                            # QC-eligible GHI only
    toa = d["toa_horizontal_wm2"]
    ver = station in VERIFIED
    F = {}
    for k in LAG_STEPS: F[f"g_lag_{k*10}min"] = g.shift(k)
    F["g_mean_1h"], F["g_std_1h"] = g.rolling(6, min_periods=4).mean(), g.rolling(6, min_periods=4).std()
    F["g_mean_3h"], F["g_std_3h"] = g.rolling(18, min_periods=12).mean(), g.rolling(18, min_periods=12).std()
    F["g_day_ago_target"] = g.shift(144 - h)                                # t0+h−24h is always ≤ t0
    if ver:
        kt0 = (g / toa).where(toa >= KT_MIN_TOA).clip(0, 1.5)
        num = g.rolling(6, min_periods=4).sum(); den = toa.where(g.notna()).rolling(6, min_periods=4).sum()
        F["g_kt_issue"], F["g_kt_mean_1h"] = kt0, (num/den).where(den >= 6*KT_MIN_TOA).clip(0, 1.5)
    else:
        kt0 = pd.Series(np.nan, index=grid); F["g_kt_issue"] = kt0; F["g_kt_mean_1h"] = kt0
    toa_t = toa.shift(-h)
    F["g_smart_persistence"] = kt0 * toa_t
    offset = (df["interval_mid"] - df["timestamp"]).iloc[0]
    mid_t = grid + offset + h*STEP
    mm = (mid_t.hour*60 + mid_t.minute).values
    F["tt_hour_sin"], F["tt_hour_cos"] = np.sin(2*np.pi*mm/1440), np.cos(2*np.pi*mm/1440)
    F["tt_doy_sin"], F["tt_doy_cos"] = np.sin(2*np.pi*(mid_t.dayofyear-1)/365.25), np.cos(2*np.pi*(mid_t.dayofyear-1)/365.25)
    F["tt_month"], F["tt_hour"] = mid_t.month.values, mid_t.hour.values
    F["tt_cos_zenith"], F["tt_solar_elevation"], F["tt_toa"] = d["cos_zenith"].shift(-h), d["solar_elevation_deg"].shift(-h), toa_t
    for c in W_FEATS: F[c] = d[c]
    for s in STATIONS: F[f"station_{s}"] = np.int8(s == station)
    X = pd.DataFrame(F, index=grid)
    # ---- baselines ----
    mid0 = grid + offset
    clim_t, clim_t_cell = clim_lookup(station, mid_t.month.values, mid_t.hour.values)
    clim_0, _ = clim_lookup(station, mid0.month.values, mid0.hour.values)
    g0 = g.to_numpy()
    if ver:
        a = A_CLEAR[mask].reindex(pd.MultiIndex.from_arrays([np.full(len(grid), station), mid_t.month.values])).to_numpy(dtype=float)
        p2 = np.where(np.isnan(kt0.to_numpy()), a, kt0.to_numpy()) * toa_t.to_numpy()
        p2 = np.where(np.isnan(g0), np.nan, p2)
    else:
        p2 = np.full(len(grid), np.nan)
    ci_t = clim_interp(station, mid_t.month.values, (mid_t.hour*60 + mid_t.minute).values.astype(float))
    ci_0 = clim_interp(station, mid0.month.values, (mid0.hour*60 + mid0.minute).values.astype(float))
    ratio_ok = (ci_0 >= 50) & ~np.isnan(ci_t)
    p3 = np.where(np.isnan(g0), np.nan, np.where(ratio_ok, g0 * ci_t / np.where(ratio_ok, ci_0, 1.0), np.maximum(g0 + ci_t - ci_0, 0.0)))
    meta = pd.DataFrame({"station": station, "issue_time": grid, "target_time": grid + h*STEP,
                         "split_issue": d["split"].to_numpy(), "split_target": d["split"].shift(-h).to_numpy(),
                         "present_issue": present, "present_target": pd.Series(present, index=grid).shift(-h, fill_value=False).to_numpy(),
                         "y": d["ghi_pyr"].shift(-h).to_numpy(dtype=float), "target_eligible": elig.shift(-h, fill_value=False).to_numpy(dtype=bool),
                         "lag0_available": ~np.isnan(g0), "group": "verified" if ver else "unverified",
                         "P1_persistence": g0, "P2_smart_persistence": p2, "P3_clim_scaled_persistence": p3,
                         "P4_day_ago": F["g_day_ago_target"].to_numpy(), "P5_climatology": clim_t}, index=grid)
    tel = F["tt_solar_elevation"].to_numpy()
    meta["daytime_known"] = ~np.isnan(tel) if ver else ~np.isnan(clim_t_cell)
    meta["daytime"] = (tel > DAYTIME_MIN_ELEVATION_DEG) if ver else (np.nan_to_num(clim_t_cell) > DAYTIME_MIN_CLIM_GHI) & meta["daytime_known"].to_numpy()
    meta["verified_night"] = ver & (np.nan_to_num(tel, nan=1.0) <= 0)
    for c in ["present_issue", "present_target", "target_eligible", "lag0_available", "daytime_known", "daytime", "verified_night"]:
        meta[c] = meta[c].astype(bool)                                       # strict booleans (object dtype would break ~ and &)
    out = pd.concat([meta, X], axis=1).reset_index(drop=True)
    if filter_rows:
        keep = out["present_issue"] & out["present_target"] & (out["split_issue"] == out["split_target"]) & out["target_eligible"]
        if splits is not None: keep &= out["split_target"].isin(splits)
        out = out[keep]
    out[FEATURES_B] = out[FEATURES_B].astype("float32")
    return out
# <<< end verbatim
for _m in MODELS_B.values():
    for _mod in _m.values():
        if list(_mod.feature_names_in_) != FEATURES_B: st.error("Track B feature order mismatch"); st.stop()

_EMPTY = lambda: pd.Series(dtype=float, index=pd.MultiIndex.from_tuples([], names=["station", "month"]))
A_CLEAR = {m: (pd.concat(list(CORE["ACLEAR_PARTS"][m].values())) if CORE["ACLEAR_PARTS"][m] else _EMPTY()) for m in ("standard", "strict")}

# ---------------- Track A feature functions (identical to the approved Stage 2 definitions)
def solar_geometry(ts_utc, lat, lon):
    t = pd.DatetimeIndex(ts_utc); doy = t.dayofyear.values; hr = t.hour.values + t.minute.values/60 + t.second.values/3600
    g = 2*np.pi/365*(doy - 1 + (hr - 12)/24)
    eqt = 229.18*(0.000075 + 0.001868*np.cos(g) - 0.032077*np.sin(g) - 0.014615*np.cos(2*g) - 0.040849*np.sin(2*g))
    decl = (0.006918 - 0.399912*np.cos(g) + 0.070257*np.sin(g) - 0.006758*np.cos(2*g) + 0.000907*np.sin(2*g)
            - 0.002697*np.cos(3*g) + 0.00148*np.sin(3*g))
    ha = np.deg2rad((hr*60 + eqt + 4*lon)/4 - 180); la = np.deg2rad(lat)
    cosz = np.clip(np.sin(la)*np.sin(decl) + np.cos(la)*np.cos(decl)*np.cos(ha), -1, 1)
    e0 = 1.000110 + 0.034221*np.cos(g) + 0.001280*np.sin(g) + 0.000719*np.cos(2*g) + 0.000077*np.sin(2*g)
    return cosz, e0

def time_geo_features(labels_clock, station):
    lab = pd.DatetimeIndex(labels_clock); mid = lab - STEP/2 if CONVENTION == "end" else lab + STEP/2
    mm = mid.hour*60 + mid.minute + mid.second/60
    f = pd.DataFrame(index=lab)
    f["hour_sin"], f["hour_cos"] = np.sin(2*np.pi*mm/1440), np.cos(2*np.pi*mm/1440)
    f["doy_sin"], f["doy_cos"] = np.sin(2*np.pi*(mid.dayofyear-1)/365.25), np.cos(2*np.pi*(mid.dayofyear-1)/365.25)
    f["month"], f["hour_of_day"] = mid.month.astype(float), mid.hour.astype(float)
    if station in VERIFIED:
        cz, e0 = solar_geometry(mid - pd.Timedelta(hours=CLOCK_OFFSET_H), META.loc[station, "latitude"], META.loc[station, "longitude"])
        f["cos_zenith"], f["solar_elevation_deg"], f["toa_horizontal_wm2"] = cz, 90 - np.degrees(np.arccos(cz)), 1361*e0*np.clip(cz, 0, None)
    else:
        f["cos_zenith"] = f["solar_elevation_deg"] = f["toa_horizontal_wm2"] = np.nan
    return f

def weather_features(w):
    w = w.copy(); rh = w["f_relative_humidity"].clip(1, 100); t = w["f_air_temperature"]
    gm = np.log(rh/100) + 17.62*t/(243.12 + t); w["f_dew_point"] = 243.12*gm/(17.62 - gm)
    for c in ["f_air_temperature", "f_relative_humidity", "f_wind_speed", "f_dew_point"]:
        w[f"{c}_mean_1h"] = w[c].rolling("60min", min_periods=4).mean(); w[f"{c}_mean_3h"] = w[c].rolling("180min", min_periods=12).mean()
    ok = lambda k: ((w.index.to_series() - w.index.to_series().shift(k)) == k*STEP).values
    w["f_air_temperature_chg_1h"] = (w["f_air_temperature"] - w["f_air_temperature"].shift(6)).where(ok(6))
    w["f_relative_humidity_chg_1h"] = (w["f_relative_humidity"] - w["f_relative_humidity"].shift(6)).where(ok(6))
    w["f_barometric_pressure_chg_3h"] = (w["f_barometric_pressure"] - w["f_barometric_pressure"].shift(18)).where(ok(18))
    for c in ["f_air_temperature", "f_relative_humidity", "f_wind_speed", "f_barometric_pressure"]: w[f"{c}_missing"] = w[c].isna().astype(float)
    w["f_wind_dir_missing"] = w["f_wind_dir_sin"].isna().astype(float)
    return w

def postprocess_A(raw, elev, station):
    p = np.where(np.asarray(raw, float) < 0, 0.0, np.asarray(raw, float))
    return np.where((station in VERIFIED) & (np.asarray(elev, float) <= 0), 0.0, p)

@st.cache_resource(show_spinner="Verifying that the app reproduces your stored Stage 3A predictions …")
def trackA_checks():
    chk = pd.read_parquet(os.path.join(S2_DIR, "features", "features_weather_test.parquet"), columns=["station", "timestamp", "mask_standard"] + FEATS_A)
    chk = chk[chk["mask_standard"].astype(bool)].sample(800, random_state=1)
    stA = pd.read_parquet(os.path.join(A_DIR, "predictions", "test_predictions_trackA.parquet"), columns=["station", "timestamp", "pred__XGB__weather__standard"])
    ref = chk[["station", "timestamp"]].merge(stA, on=["station", "timestamp"], how="left")["pred__XGB__weather__standard"].to_numpy(float)
    raw = MODEL_A.predict(chk[FEATS_A].astype(float))
    mine = np.where(raw < 0, 0.0, raw)
    mine = np.where(chk["station"].isin(VERIFIED).to_numpy() & (chk["solar_elevation_deg"].to_numpy(float) <= 0), 0.0, mine)
    d_model = float(np.nanmax(np.abs(mine - ref)))
    d_time = max(float(np.nanmax(np.abs(time_geo_features(g["timestamp"], s)[c].to_numpy(float) - g[c].to_numpy(float)))) if g[c].notna().any() else 0.0
                 for s, g in chk.groupby("station") for c in ["hour_sin", "doy_sin", "month", "cos_zenith", "toa_horizontal_wm2"])
    return {"model": d_model, "time": d_time, "ok": d_model < 1e-3 and d_time < 1e-6}

# ================================================================ STATION DATA (only the selected station; cached)
LOAD_COLS_B = ["station", "timestamp", "interval_start", "interval_mid", "split", "metadata_verified", "geometry_available", "ghi_pyr",
               "target_available", "qc_level", "pre_sensor_start", "mask_standard", "mask_strict", "continuity_break_before",
               "cos_zenith", "solar_elevation_deg", "toa_horizontal_wm2", "month", "hour_of_day"] + W_FEATS

@st.cache_data(show_spinner="Loading station data …", max_entries=9)
def load_station(station):
    series = pd.read_parquet(os.path.join(S2_DIR, "processed_by_station", f"stage2_processed_{station}.parquet"), columns=LOAD_COLS_B)
    flt = [("station", "=", station)]
    histA = pq.read_table(os.path.join(A_DIR, "predictions", "test_predictions_trackA.parquet"), filters=flt,
                          columns=["station", "timestamp", "daytime", "mask_standard", "ghi_pyr", "pred__XGB__weather__standard"]).to_pandas()
    histA["timestamp"] = pd.to_datetime(histA["timestamp"])
    histB = pq.read_table(os.path.join(B_DIR, "predictions", "test_predictions_trackB.parquet"), filters=flt,
                          columns=["eval_population", "horizon", "station", "issue_time", "target_time", "y",
                                   "raw__XGB__standard", "raw__XGB__strict"]).to_pandas()
    tr = series[series["split"] == "train"]
    ranges = tr[["f_air_temperature", "f_relative_humidity", "f_wind_speed", "f_barometric_pressure"]].quantile([0.01, 0.99])
    aclear = {}
    if station in VERIFIED:                      # Stage 3B smart-persistence fallback table for this station (train split only)
        for mask in ("standard", "strict"):
            m = tr[f"mask_{mask}"].eq(True).fillna(False).astype(bool) & (tr["toa_horizontal_wm2"] > 0).fillna(False)
            g = tr[m].groupby("month"); a = g["ghi_pyr"].sum()/g["toa_horizontal_wm2"].sum()
            a.index = pd.MultiIndex.from_arrays([[station]*len(a), a.index], names=["station", "month"]); aclear[mask] = a
    return {"series": series, "histA": histA, "histB": histB, "ranges": ranges, "aclear": aclear}

def station_data(station):
    d = load_station(station)
    for mask, a in d["aclear"].items():
        if station not in CORE["ACLEAR_PARTS"][mask]:
            CORE["ACLEAR_PARTS"][mask][station] = a
        A_CLEAR[mask] = pd.concat(list(CORE["ACLEAR_PARTS"][mask].values()))
    return d

# ================================================================ LIVE WEATHER + LIVE GHI (Track A)
VARS = "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,surface_pressure,shortwave_radiation,cloud_cover"

@st.cache_data(ttl=24*3600, show_spinner=False)
def geocode(station):
    r = requests.get("https://geocoding-api.open-meteo.com/v1/search", params={"name": station, "count": 1, "country_code": "PK"}, timeout=8)
    r.raise_for_status(); g = r.json()["results"][0]
    return float(g["latitude"]), float(g["longitude"])

def weather_location(station):
    """Verified stations: Stage 2 Header coordinates. Unverified: city-centre (Open-Meteo geocoding) ONLY to choose the weather
    grid cell — never used as station metadata or for solar geometry (the models never used geometry for these stations)."""
    if station in VERIFIED:
        return float(META.loc[station, "latitude"]), float(META.loc[station, "longitude"]), "verified station coordinates"
    lat, lon = geocode(station)
    return lat, lon, "city-centre location (station coordinates unverified)"

@st.cache_data(ttl=600, show_spinner="Fetching live weather from Open-Meteo …")
def fetch_weather(station, nonce=0):
    try:
        lat, lon, note = weather_location(station)
        r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=10, params={
            "latitude": lat, "longitude": lon, "hourly": VARS, "current": VARS + ",precipitation,is_day",
            "past_hours": 8, "forecast_hours": 25, "wind_speed_unit": "ms", "timezone": "GMT"})
        r.raise_for_status(); js = r.json(); js["current"]["time"]
        return {"ok": True, "js": js, "lat": lat, "lon": lon, "note": note, "fetched": time.time()}
    except Exception as e:
        return {"ok": False, "msg": f"Live weather unavailable ({type(e).__name__}). Check the internet connection and press Refresh."}

def live_ghi(station, wx):
    js, cur = wx["js"], wx["js"]["current"]
    h = pd.DataFrame(js["hourly"]); h["time"] = pd.to_datetime(h["time"])
    h = pd.concat([h, pd.DataFrame([{**{k: cur.get(k) for k in h.columns if k != "time"}, "time": pd.to_datetime(cur["time"])}])])
    h = h.drop_duplicates("time", keep="last").sort_values("time").set_index("time")
    now = pd.Timestamp.now(tz="UTC").tz_localize(None); end_live = min(now.floor("10min"), pd.to_datetime(cur["time"]).floor("10min"))
    grid = pd.date_range(end_live - pd.Timedelta(hours=6), h.index.max().floor("10min"), freq="10min")
    wd = np.deg2rad(h["wind_direction_10m"].astype(float))
    src = pd.DataFrame({"f_air_temperature": h["temperature_2m"], "f_relative_humidity": h["relative_humidity_2m"], "f_wind_speed": h["wind_speed_10m"],
                        "f_wind_dir_sin": np.sin(wd), "f_wind_dir_cos": np.cos(wd), "f_barometric_pressure": h["surface_pressure"],
                        "ref": h["shortwave_radiation"]}, index=h.index).astype(float)
    g10 = src.reindex(src.index.union(grid)).interpolate(method="time", limit_area="inside").reindex(grid)   # hourly → 10-min
    if station in PRESSURE_EXCLUDED: g10["f_barometric_pressure"] = np.nan                                  # as in training
    clock = grid + pd.Timedelta(hours=CLOCK_OFFSET_H)
    wb = weather_features(g10.drop(columns="ref")); wb.index = clock
    X = pd.DataFrame({f"station_{s}": float(s == station) for s in STATIONS}, index=clock).join(time_geo_features(clock, station)).join(wb)[FEATS_A]
    est = postprocess_A(MODEL_A.predict(X.astype(float)), X["solar_elevation_deg"], station)
    out = pd.DataFrame({"time_pkt": grid.tz_localize("UTC").tz_convert("Asia/Karachi").tz_localize(None), "estimate": est,
                        "reference": g10["ref"].to_numpy(), "elev": X["solar_elevation_deg"].to_numpy(), "future": grid > end_live,
                        "complete": (X.notna().sum(axis=1) >= len(FEATS_A) - 6).to_numpy()})
    out = out[out["complete"]]
    live_rows = out[~out["future"]]
    if live_rows.empty: return None
    now_row = live_rows.iloc[-1]; xnow = X.loc[clock[grid == end_live][0]]
    rng = station_data(station)["ranges"]; oor = []
    for c in ["f_air_temperature", "f_relative_humidity", "f_wind_speed", "f_barometric_pressure"]:
        lo, hi, v = rng.loc[0.01, c], rng.loc[0.99, c], xnow[c]
        if pd.notna(lo) and pd.notna(v) and not lo <= v <= hi:
            oor.append(f"{c[2:].replace('_', ' ')} {v:.1f} (training 1–99 %: {lo:.1f}–{hi:.1f})")
    return {"series": out, "now": now_row, "oor": oor, "n_missing": int(xnow.isna().sum())}

# ================================================================ HISTORICAL (genuine observations vs stored Track A estimates)
def official_metrics(station):
    m = METRICS_A[(METRICS_A["eval_population"] == "STANDARD") & (METRICS_A["train_mask"] == "standard") & (METRICS_A["hours"] == "daytime")
                  & (METRICS_A["output"] == "postprocessed") & (METRICS_A["group"] == f"station:{station}")]
    return m.set_index("model")

# ================================================================ FORECASTING (original Stage 3B models)
def blank_future(df, issue_time):
    """Remove every MEASURED value after the issue time; only deterministic time/solar-geometry columns remain."""
    h = df.copy(); fut = h["timestamp"] > issue_time
    h.loc[fut, "ghi_pyr"] = np.nan
    for c in ["target_available", "mask_standard", "mask_strict"]: h.loc[fut, c] = False
    h.loc[fut, "qc_level"] = pd.NA
    for c in W_FEATS: h.loc[fut, c] = True if h[c].dtype == bool else np.nan
    return h

def _issue_frame(station, issue_time, mask, hsteps):
    s = station_data(station)["series"]
    part = s[(s["timestamp"] >= issue_time - pd.Timedelta(days=2)) & (s["timestamp"] <= issue_time + pd.Timedelta(hours=4))]
    return build_station(blank_future(part, issue_time), station, mask, hsteps, filter_rows=False).set_index("issue_time").loc[[issue_time]]

def forecast_from(station, issue_time, mask):
    s = station_data(station)["series"]; rows = []
    for hz, hsteps in HORIZONS.items():
        fr = _issue_frame(station, issue_time, mask, hsteps)
        raw = float(MODELS_B[mask][hz].predict(fr[FEATURES_B])[0])
        fc = 0.0 if (raw < 0 or bool(fr["verified_night"].iloc[0])) else raw
        tgt = issue_time + hsteps*STEP; obs = s.loc[s["timestamp"] == tgt, "ghi_pyr"]
        rows.append({"key": hz, "Horizon": HLAB[hz], "Issued": issue_time, "Target time": tgt, "Forecast (W/m²)": fc,
                     "Measured later (W/m²)": float(obs.iloc[0]) if len(obs) else np.nan,
                     "Baseline (W/m²)": float(fr["P2_smart_persistence" if station in VERIFIED else "P3_clim_scaled_persistence"].iloc[0]),
                     "GHI at issue": bool(fr["lag0_available"].iloc[0])})
    return pd.DataFrame(rows)

@st.cache_data(show_spinner="Verifying the forecasting pipeline against your stored Stage 3B predictions …")
def check_forecasting(station, mask):
    hb = station_data(station)["histB"]; pop = "STANDARD" if mask == "standard" else "STRICT"
    hb = hb[(hb["eval_population"] == pop) & hb[f"raw__XGB__{mask}"].notna()]; worst, n = 0.0, 0
    for hz, hsteps in HORIZONS.items():
        sub = hb[hb["horizon"] == hz]
        for it, rv in zip(*[sub.sample(min(3, len(sub)), random_state=2)[c] for c in ("issue_time", f"raw__XGB__{mask}")]):
            fr = _issue_frame(station, pd.Timestamp(it), mask, hsteps)
            worst = max(worst, abs(float(MODELS_B[mask][hz].predict(fr[FEATURES_B])[0]) - float(rv))); n += 1
    return worst, n

def forecast_days(station, mask):
    hb = station_data(station)["histB"]; pop = "STANDARD" if mask == "standard" else "STRICT"
    return sorted(pd.to_datetime(hb.loc[hb["eval_population"] == pop, "issue_time"]).dt.normalize().unique())

def peak_hour(station):
    c = CLIM_S2[(CLIM_S2["station"] == station) & CLIM_S2["usable"]]
    return int(c.groupby("hour_of_day")["ghi_mean"].mean().idxmax())

# ================================================================ SIDEBAR + NAVIGATION
PAGES = ["🏠  Home", "🌤️  Live Weather", "☀️  Live GHI Estimation", "📈  Historical Analysis", "🔮  Future Forecasting", "ℹ️  About SolarSense"]
if "station" not in st.session_state: st.session_state.station = "Multan"
if "page" not in st.session_state: st.session_state.page = PAGES[0]
if "nonce" not in st.session_state: st.session_state.nonce = 0

def pick_station(s): st.session_state.station = s
def goto(p): st.session_state.page = p

with st.sidebar:
    html(f"<div style='display:flex;align-items:center;gap:10px;margin:4px 0 14px'>{svg_sun(0.9, 46)}"
         f"<div><div style='font-family:'Plus Jakarta Sans',system-ui,sans-serif;font-weight:800;font-size:1.15rem;line-height:1.1'>SOLARSENSE<br>"
         f"<span style='color:{YELLOW}'>PAKISTAN</span></div></div></div>")
    st.radio("Navigate", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    st.selectbox("Station", STATIONS, key="station")
    STN = st.session_state.station
    html(f"<span class='pill {'ok' if STN in VERIFIED else 'warn'}'>{'✓ verified coordinates' if STN in VERIFIED else '⚠ coordinates unverified'}</span>")
    if st.button("↻  Refresh live weather"): st.session_state.nonce += 1
    st.divider()
    chkA = trackA_checks()
    ver_ok = CORE["XGB_HAVE"] == CORE["XGB_NEED"]
    ver_note = "" if ver_ok else " (models trained with " + str(CORE["XGB_NEED"]) + ")"
    html("<div class='label'>System status</div>"
         f"<span class='pill {'ok' if chkA['ok'] else 'warn'}'>Track A check {'passed' if chkA['ok'] else 'FAILED'}</span>"
         f"<span class='pill {'ok' if ver_ok else 'warn'}'>XGBoost {CORE['XGB_HAVE']}{ver_note}</span>")

if not chkA["ok"]:
    st.error(f"Consistency check failed (model Δ {chkA['model']:.1e}, time Δ {chkA['time']:.1e}). Results would be unreliable, so the app stops here.")
    st.stop()

PAGE = st.session_state.page
WX = fetch_weather(STN, st.session_state.nonce)
LIVE = live_ghi(STN, WX) if WX["ok"] else None

def hero(kicker, title, sub):
    html(f"<div class='hero'><div class='kicker'>{kicker}</div><h1>{title}</h1><div class='sub'>{sub}</div></div>")

def live_unavailable(msg=None):
    html(f"<div class='warnbox'>⚠️ {msg or WX.get('msg', 'Live weather unavailable.')} Historical analysis and forecasting still work.</div>")

def day_night(station, live):
    if station in VERIFIED and pd.notna(live["now"]["elev"]):
        e = float(live["now"]["elev"]); return e > 0, f"solar elevation {e:.1f}°"
    isday = WX["js"]["current"].get("is_day")
    return bool(isday), "Open-Meteo day/night flag (no verified station geometry)"

# ================================================================ PAGES
if PAGE == PAGES[0]:   # ---------------------------------------------------------------- HOME
    hero("AI-powered solar intelligence", "SOLARSENSE PAKISTAN", "AI-Powered Solar Irradiance Estimation &amp; Future Forecasting Platform")
    section("Choose a station", "📍")
    cols = st.columns(3)
    for i, s in enumerate(STATIONS):
        with cols[i % 3]:
            st.button(f"{'☀️' if s == STN else '📍'}  {s}{'' if s in VERIFIED else '  ·  unverified'}", key=f"stbtn_{s}",
                      type="primary" if s == STN else "secondary", on_click=pick_station, args=(s,))
    section(f"{STN} at a glance", "⚡")
    c = st.columns(4)
    if LIVE:
        isday, _ = day_night(STN, LIVE)
        c[0].markdown(card("Live estimated GHI", f"{LIVE['now']['estimate']:.0f}", "W/m²", "Track A model estimate", svg_sun(LIVE['now']['estimate']/1000, 56) if isday else svg_moon(56)), unsafe_allow_html=True)
        cur = WX["js"]["current"]
        c[1].markdown(card("Temperature", f"{cur.get('temperature_2m', float('nan')):.1f}", "°C", "Open-Meteo live", svg_icon("therm", 52)), unsafe_allow_html=True)
        c[2].markdown(card("Cloud cover", f"{cur.get('cloud_cover', float('nan')):.0f}", "%", "Open-Meteo live", svg_cloud(cur.get('cloud_cover') or 0, 56)), unsafe_allow_html=True)
    else:
        with c[0]: live_unavailable()
    om = official_metrics(STN)
    if "XGB__weather__standard" in om.index:
        c[3].markdown(card("Historical accuracy (RMSE)", f"{om.loc['XGB__weather__standard', 'RMSE']:.0f}", "W/m²",
                           f"R² {om.loc['XGB__weather__standard', 'R2']:.2f} · stored test metrics, daytime", svg_icon("gauge", 52)), unsafe_allow_html=True)
    section("Explore", "🧭")
    g = st.columns(4)
    for col, (p, d) in zip(g, [(PAGES[1], "Temperature, humidity, wind, cloud, pressure, rain"), (PAGES[2], "Live GHI from your Track A model"),
                               (PAGES[3], "Observed vs estimated, scatter, errors"), (PAGES[4], "Track B forecasts at +10 min, +1 h, +3 h")]):
        with col:
            html(f"<div class='glass'><div style='font-weight:700'>{p}</div><div class='note'>{d}</div></div>")
            st.button("Open", key=f"go_{p}", on_click=goto, args=(p,))

elif PAGE == PAGES[1]:   # ---------------------------------------------------------------- LIVE WEATHER
    hero("Live weather", f"{STN}", "Real-time conditions from Open-Meteo, converted to the units your models were trained on")
    if not WX["ok"]:
        live_unavailable()
    else:
        cur = WX["js"]["current"]; t = pd.Timestamp(cur["time"]).tz_localize("UTC").tz_convert("Asia/Karachi")
        val = lambda k: cur.get(k) if cur.get(k) is not None else float("nan")
        temp, rh, ws, wdir, cc, pr, rain = (val("temperature_2m"), val("relative_humidity_2m"), val("wind_speed_10m"), val("wind_direction_10m"),
                                            val("cloud_cover"), val("surface_pressure"), val("precipitation"))
        warm = pd.notna(temp) and temp >= 20
        compass = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int(((wdir if pd.notna(wdir) else 0) + 22.5) // 45) % 8]
        html(f"<span class='pill sun'>🕒 {t:%d %b %Y, %H:%M} PKT</span><span class='pill'>📍 {WX['note']} ({WX['lat']:.2f}, {WX['lon']:.2f})</span>")
        st.write("")
        r1 = st.columns(3); r2 = st.columns(3)
        r1[0].markdown(card("Temperature", f"{temp:.1f}", "°C", "warm conditions" if warm else "cool conditions",
                            svg_sun(0.85, 64) if warm else svg_icon("snow", 58), bar=(temp + 10)/60*100, bar_color=ORANGE if warm else BLUE), unsafe_allow_html=True)
        r1[1].markdown(card("Relative humidity", f"{rh:.0f}", "%", "share of moisture the air can hold", svg_icon("drop", 58), bar=rh, bar_color=BLUE), unsafe_allow_html=True)
        r1[2].markdown(card("Wind speed", f"{ws:.1f}", "m/s", f"from {compass} ({wdir:.0f}°) · {ws*3.6:.0f} km/h", svg_icon("wind", 58), bar=ws/15*100, bar_color="#9fd3ff"), unsafe_allow_html=True)
        r2[0].markdown(card("Cloud cover", f"{cc:.0f}", "%", "clear" if cc < 20 else ("partly cloudy" if cc < 70 else "overcast"), svg_cloud(cc, 64), bar=cc, bar_color=WHITE), unsafe_allow_html=True)
        r2[1].markdown(card("Surface pressure", f"{pr:.0f}", "hPa", "station-level pressure (not sea-level)" + (" · not used for Lahore, as in training" if STN in PRESSURE_EXCLUDED else ""),
                            svg_icon("gauge", 58)), unsafe_allow_html=True)
        r2[2].markdown(card("Precipitation", f"{rain:.1f}", "mm", "in the current interval", svg_icon("rain", 58), bar=min(rain, 10)/10*100, bar_color=BLUE), unsafe_allow_html=True)
        section("Next 24 hours — Open-Meteo weather forecast", "🗓️")
        h = pd.DataFrame(WX["js"]["hourly"]); h["time"] = pd.to_datetime(h["time"]).dt.tz_localize("UTC").dt.tz_convert("Asia/Karachi").dt.tz_localize(None)
        a, b = st.columns(2)
        f1 = go.Figure(go.Scatter(x=h["time"], y=h["temperature_2m"], mode="lines", line=dict(color=ORANGE, width=2.5, shape="spline"),
                                  fill="tozeroy", fillcolor="rgba(255,122,69,.10)", name="Temperature", hovertemplate="%{y:.1f} °C<extra></extra>"))
        f1.add_vline(x=t.tz_localize(None), line=dict(color=MUTED, dash="dot"))
        a.plotly_chart(style_fig(f1, 280, "°C").update_layout(title="Temperature", showlegend=False).update_yaxes(rangemode="normal"), config=PCONF, width="stretch")
        f2 = go.Figure(go.Bar(x=h["time"], y=h["cloud_cover"], marker=dict(color=BLUE, cornerradius=4), name="Cloud cover", hovertemplate="%{y:.0f} %<extra></extra>"))
        f2.add_vline(x=t.tz_localize(None), line=dict(color=MUTED, dash="dot"))
        b.plotly_chart(style_fig(f2, 280, "%").update_layout(title="Cloud cover", showlegend=False, bargap=0.15).update_yaxes(range=[0, 100]), config=PCONF, width="stretch")

elif PAGE == PAGES[2]:   # ---------------------------------------------------------------- LIVE GHI
    hero("Live GHI estimation · Track A", f"{STN}", "Your original XGBoost estimation model (41 weather features) applied to live weather")
    if not WX["ok"]: live_unavailable()
    elif LIVE is None: live_unavailable("Not enough live weather to build the model inputs yet.")
    else:
        n = LIVE["now"]; isday, dn_src = day_night(STN, LIVE); g = float(n["estimate"])
        left, right = st.columns([1.15, 1])
        with left:
            fig = go.Figure(go.Indicator(mode="gauge+number", value=g, number=dict(suffix=" W/m²", font=dict(size=44, color=WHITE, family="Plus Jakarta Sans, Inter, system-ui, sans-serif")),
                gauge=dict(axis=dict(range=[0, 1100], tickcolor=MUTED, tickfont=dict(color=MUTED)), bar=dict(color=YELLOW, thickness=0.28),
                           bgcolor="rgba(255,255,255,.04)", borderwidth=0,
                           steps=[dict(range=[0, 300], color="rgba(90,169,255,.12)"), dict(range=[300, 700], color="rgba(255,194,61,.10)"),
                                  dict(range=[700, 1100], color="rgba(255,122,69,.12)")])))
            fig.update_layout(height=320, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=30, r=30, t=30, b=0), font=dict(color=WHITE))
            with st.container(border=True):
                html(f"<div class='kicker'>LIVE ESTIMATED GHI · {STN}</div>")
                st.plotly_chart(fig, config=PCONF, width="stretch")
                html(f"<div class='note'>Interval ending {n['time_pkt']:%d %b %Y, %H:%M} PKT · a model estimate, <b>not</b> a sensor measurement</div>")
        with right:
            html(f"<div class='glass' style='text-align:center'>{svg_sun(g/1000, 150) if isday else svg_moon(150)}"
                 f"<div class='value' style='margin-top:6px'>{'Daytime' if isday else 'Night-time'}</div><div class='note'>{dn_src}</div>"
                 f"<div style='margin-top:12px'><span class='pill sun'>📍 {STN}</span>"
                 f"<span class='pill'>🕒 weather {pd.Timestamp(WX['js']['current']['time']).tz_localize('UTC').tz_convert('Asia/Karachi'):%H:%M} PKT</span></div></div>")
        st.write("")
        c = st.columns(3)
        c[0].markdown(card("Open-Meteo modelled GHI", f"{n['reference']:.0f}", "W/m²", "independent reference from the weather model", svg_icon("gauge", 50)), unsafe_allow_html=True)
        c[1].markdown(card("Live measured GHI", "—", "", "not available: no live pyranometer feed exists"), unsafe_allow_html=True)
        c[2].markdown(card("Model inputs", f"{len(FEATS_A) - LIVE['n_missing']}/{len(FEATS_A)}", "features",
                           "missing inputs are passed as NaN, exactly as in training (XGBoost handles them)"), unsafe_allow_html=True)
        if LIVE["oor"]: html(f"<div class='warnbox' style='margin-top:12px'>⚠️ Inputs outside this station's training range: {'; '.join(LIVE['oor'])}. Treat the estimate with extra caution.</div>")
        section("Live estimate — last 6 hours", "📡")
        show_outlook = st.toggle("Also show estimates for the next 24 h from Open-Meteo forecast weather (Track A on forecast inputs — not a Track B forecast)", value=False)
        s = LIVE["series"]; p = s[~s["future"]]; f = s[s["future"]]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=p["time_pkt"], y=p["estimate"], mode="lines+markers", name="Live estimated GHI (Track A)",
                                 line=dict(color=YELLOW, width=3, shape="spline"), marker=dict(size=8, line=dict(color=SURF, width=2)),
                                 hovertemplate="%{y:.0f} W/m²"))
        ref = s if show_outlook else p
        fig.add_trace(go.Scatter(x=ref["time_pkt"], y=ref["reference"], mode="lines", name="Open-Meteo modelled GHI", line=dict(color=BLUE, width=2), hovertemplate="%{y:.0f} W/m²"))
        if show_outlook:
            fig.add_trace(go.Scatter(x=f["time_pkt"], y=f["estimate"], mode="lines", name="Estimate from FORECAST weather", line=dict(color=YELLOW, width=2, dash="dash"),
                                     hovertemplate="%{y:.0f} W/m²"))
        fig.add_vline(x=n["time_pkt"], line=dict(color=MUTED, dash="dot")); fig.add_annotation(x=n["time_pkt"], y=1, yref="paper", text="now", showarrow=False, font=dict(color=MUTED), yshift=8)
        st.plotly_chart(style_fig(fig, 400, "GHI (W/m²)", "Time (PKT)"), config=PCONF, width="stretch")
        html("<div class='note'>Open-Meteo gives hourly weather; it is interpolated to the 10-minute steps the model was trained on.</div>")

elif PAGE == PAGES[3]:   # ---------------------------------------------------------------- HISTORICAL
    hero("Historical GHI analysis · test period", f"{STN}", "Pyranometer observations vs your Track A model's stored estimates, Nov 2016 – Apr 2017")
    d = station_data(STN)["histA"]; d = d[d["mask_standard"].astype(bool)]
    day = d[d["daytime"].astype(bool)].assign(error=lambda x: x["pred__XGB__weather__standard"] - x["ghi_pyr"])
    om = official_metrics(STN)
    if "XGB__weather__standard" in om.index:
        o = om.loc["XGB__weather__standard"]; c = st.columns(5)
        for col, (k, v, u) in zip(c, [("MAE", f"{o['MAE']:.1f}", "W/m²"), ("RMSE", f"{o['RMSE']:.1f}", "W/m²"), ("R²", f"{o['R2']:.3f}", ""),
                                       ("Bias (MBE)", f"{o['MBE']:+.1f}", "W/m²"), ("Daytime intervals", f"{int(o['n']):,}", "")]):
            col.markdown(card(k, v, u, "official stored test metric"), unsafe_allow_html=True)
    section("Observed vs estimated — time series", "📈")
    lo, hi = d["timestamp"].min().date(), d["timestamp"].max().date()
    a, b = st.columns([1, 2])
    start = a.date_input("Start date", value=min(hi, lo + pd.Timedelta(days=60)), min_value=lo, max_value=hi)
    ndays = b.slider("Days to show", 1, 14, 3)
    w = d[(d["timestamp"] >= pd.Timestamp(start)) & (d["timestamp"] < pd.Timestamp(start) + pd.Timedelta(days=ndays))]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=w["timestamp"], y=w["ghi_pyr"], name="Observed GHI (pyranometer)", line=dict(color=WHITE, width=2), hovertemplate="%{y:.0f} W/m²"))
    fig.add_trace(go.Scatter(x=w["timestamp"], y=w["pred__XGB__weather__standard"], name="Estimated GHI (Track A model)", line=dict(color=YELLOW, width=2), hovertemplate="%{y:.0f} W/m²"))
    st.plotly_chart(style_fig(fig, 420, "GHI (W/m²)", f"Time (training-clock labels, UTC{CLOCK_OFFSET_H:+g} h)"), config=PCONF, width="stretch")
    g_ = d.assign(date=d["timestamp"].dt.normalize()).groupby("date")
    daily = (g_[["ghi_pyr", "pred__XGB__weather__standard"]].mean()*24/1000)[g_.size() >= 130]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily.index, y=daily["ghi_pyr"], name="Observed", line=dict(color=WHITE, width=1.6), hovertemplate="%{y:.2f} kWh/m²"))
    fig.add_trace(go.Scatter(x=daily.index, y=daily["pred__XGB__weather__standard"], name="Estimated", line=dict(color=YELLOW, width=1.6), hovertemplate="%{y:.2f} kWh/m²"))
    html("<div class='label' style='margin-top:10px'><b style='color:#e9eef7'>Date-wise GHI</b> · days with ≥ 130 of 144 intervals</div>")
    st.plotly_chart(style_fig(fig, 320, "Daily irradiation (kWh/m²/day)"), config=PCONF, width="stretch")
    section("Accuracy and errors (daytime)", "🎯")
    a, b = st.columns(2)
    sc = day.sample(min(6000, len(day)), random_state=1); lim = float(max(sc["ghi_pyr"].max(), sc["pred__XGB__weather__standard"].max(), 100))
    fig = go.Figure(go.Scattergl(x=sc["ghi_pyr"], y=sc["pred__XGB__weather__standard"], mode="markers", name="10-min intervals",
                                 marker=dict(size=5, color=YELLOW, opacity=0.35), hovertemplate="observed %{x:.0f} · estimated %{y:.0f} W/m²<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", name="Perfect estimate", line=dict(color=MUTED, dash="dash"), hoverinfo="skip"))
    fig.update_layout(hovermode="closest")
    a.markdown(f"<div class='label'><b style='color:#e9eef7'>Actual vs predicted</b> · {len(sc):,} daytime intervals shown</div>", unsafe_allow_html=True)
    a.plotly_chart(style_fig(fig, 420, "Estimated GHI (W/m²)", "Observed GHI (W/m²)").update_layout(hovermode="closest")
                   .update_xaxes(range=[0, lim]).update_yaxes(range=[0, lim]), config=PCONF, width="stretch")
    fig = go.Figure(go.Histogram(x=day["error"], nbinsx=70, marker=dict(color=BLUE, line=dict(color=SURF, width=1)), name="Error",
                                 hovertemplate="error %{x} W/m²: %{y} intervals<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=WHITE, width=1))
    b.markdown("<div class='label'><b style='color:#e9eef7'>Error distribution</b> · estimated − observed</div>", unsafe_allow_html=True)
    b.plotly_chart(style_fig(fig, 420, "Intervals", "Error = estimated − observed (W/m²)").update_layout(showlegend=False, hovermode="closest"),
                   config=PCONF, width="stretch")
    bh = day.assign(hour=day["timestamp"].dt.hour).groupby("hour")["error"].agg(bias="mean", rmse=lambda e: float(np.sqrt(np.mean(e**2))))
    fig = go.Figure()
    fig.add_trace(go.Bar(x=bh.index, y=bh["rmse"], name="RMSE", marker=dict(color=BLUE, cornerradius=4), hovertemplate="%{y:.0f} W/m²"))
    fig.add_trace(go.Scatter(x=bh.index, y=bh["bias"], name="Bias (mean error)", mode="lines+markers", line=dict(color=ORANGE, width=2.5), marker=dict(size=8), hovertemplate="%{y:+.0f} W/m²"))
    html("<div class='label' style='margin-top:10px'><b style='color:#e9eef7'>Error by hour of day</b> · daytime test period</div>")
    st.plotly_chart(style_fig(fig, 340, "W/m²", "Hour of day (training clock)").update_yaxes(rangemode="normal"), config=PCONF, width="stretch")
    names = {"XGB__weather__standard": "XGBoost · weather (app model)", "RF__weather__standard": "Random Forest · weather",
             "B3_Ridge__weather__standard": "Ridge · weather", "B1_climatology__standard": "Climatology baseline"}
    tb = om.loc[[m for m in names if m in om.index], ["RMSE", "MAE", "MBE", "R2"]].rename(index=names).round(2)
    if len(tb):
        section("Model comparison — stored Stage 3A test metrics", "🏁"); st.dataframe(tb, width="stretch")

elif PAGE == PAGES[4]:   # ---------------------------------------------------------------- FORECASTING
    hero("Future GHI forecasting", f"{STN}", "Part 1: outlook from now using forecast weather · Part 2: your Track B models, tested on measured data")
    section("Part 1 · Next 24 hours from now", "🌅")
    if not WX["ok"]: live_unavailable()
    elif LIVE is None or LIVE["series"]["future"].sum() == 0: live_unavailable("Forecast weather for the coming hours is not available right now.")
    else:
        sr = LIVE["series"]; nowt = LIVE["now"]["time_pkt"]; fut = sr[sr["future"]]
        html("<div class='glass'><b>What this is.</b> <span class='note' style='font-size:.9rem'>Your Track A estimation model applied to Open-Meteo's "
             "<i>forecast</i> weather for the coming hours. It is an <b>outlook</b>, not a Track B forecast: Track B needs live measured GHI, which does not exist.</span></div>")
        cols = st.columns(3)
        for col, (lab, dt) in zip(cols, [("+1 hour", pd.Timedelta(hours=1)), ("+3 hours", pd.Timedelta(hours=3)), ("+6 hours", pd.Timedelta(hours=6))]):
            tgt = nowt + dt; row = fut.iloc[(fut["time_pkt"] - tgt).abs().argsort()[:1]]
            if row.empty or abs(row["time_pkt"].iloc[0] - tgt) > pd.Timedelta(minutes=10):
                col.markdown(card(lab, "—", "", "no forecast weather for this time"), unsafe_allow_html=True); continue
            v = float(row["estimate"].iloc[0]); isday_t = (row["elev"].iloc[0] > 0) if STN in VERIFIED and pd.notna(row["elev"].iloc[0]) else v > 1
            col.markdown(f"<div class='glass fc'><div class='h'>{lab}</div>{svg_sun(v/1000, 70) if isday_t else svg_moon(70)}"
                         f"<div class='kicker' style='margin-top:4px'>OUTLOOK</div><div class='value'>{v:.0f} <small>W/m²</small></div>"
                         f"<div class='note'>for {row['time_pkt'].iloc[0]:%d %b, %H:%M} PKT</div>"
                         f"<div style='margin-top:10px'><span class='pill'>Open-Meteo GHI {row['reference'].iloc[0]:.0f}</span></div></div>", unsafe_allow_html=True)
        p_ = sr[~sr["future"]]; fig = go.Figure()
        fig.add_trace(go.Scatter(x=p_["time_pkt"], y=p_["estimate"], name="Live estimate (last 6 h)", line=dict(color=YELLOW, width=3), hovertemplate="%{y:.0f} W/m²"))
        fig.add_trace(go.Scatter(x=fut["time_pkt"], y=fut["estimate"], name="Outlook from forecast weather", line=dict(color=YELLOW, width=2.5, dash="dash"), hovertemplate="%{y:.0f} W/m²"))
        fig.add_trace(go.Scatter(x=sr["time_pkt"], y=sr["reference"], name="Open-Meteo modelled GHI", line=dict(color=BLUE, width=1.8), hovertemplate="%{y:.0f} W/m²"))
        fig.add_vline(x=nowt, line=dict(color=MUTED, dash="dot")); fig.add_annotation(x=nowt, y=1, yref="paper", text="now", showarrow=False, font=dict(color=MUTED), yshift=8)
        st.plotly_chart(style_fig(fig, 380, "GHI (W/m²)", "Time (PKT)"), config=PCONF, width="stretch")
    section("Part 2 · Track B forecasting models (tested on measured data)", "🔮")
    html("<div class='glass'><b>How these forecasts work.</b> <span class='note' style='font-size:.9rem'>The Track B models need the station's "
         "<i>measured</i> GHI up to the moment a forecast is issued. No live pyranometer feed exists, so forecasts are issued at a time you choose in the "
         "test period, using only data measured before it. The measurements that came afterwards are shown so you can judge each forecast.</span></div>")
    st.write("")
    a, b, c = st.columns([1, 1.2, 1.6])
    strict_ok = STN not in SOILING_RISK
    model_type = a.radio("Model type", ["Standard", "Strict"] if strict_ok else ["Standard"], horizontal=True,
                         help="Standard: trained on the standard QC mask. Strict: trained on strict QC (qc_level 0, no Quetta).")
    mask = model_type.lower()
    if not strict_ok: a.caption("Strict models exclude Quetta (soiling risk).")
    days = forecast_days(STN, mask)
    day_sel = b.selectbox("Forecast day", days, index=len(days)//2, format_func=lambda x: f"{pd.Timestamp(x):%d %b %Y}")
    hour = c.slider("Issue hour (training clock)", 0, 23, max(0, peak_hour(STN) - 2))
    issue = pd.Timestamp(day_sel) + pd.Timedelta(hours=hour)
    s = station_data(STN)["series"]
    if issue not in set(s["timestamp"]): issue = s.loc[s["timestamp"] <= issue, "timestamp"].max()
    with st.spinner("Running the Track B models …"):
        fc = forecast_from(STN, issue, mask); chk_d, chk_n = check_forecasting(STN, mask)
    html(f"<span class='pill sun'>🕒 issued {issue:%d %b %Y, %H:%M}</span><span class='pill'>model XGB · {mask}</span>"
         f"<span class='pill {'ok' if chk_d < 1e-3 else 'warn'}'>{'✓' if chk_d < 1e-3 else '✗'} pipeline reproduces {chk_n} stored forecasts (max Δ {chk_d:.1e} W/m²)</span>")
    if not fc["GHI at issue"].iloc[0]: html("<div class='warnbox' style='margin-top:8px'>⚠️ No QC-eligible measured GHI at the issue time — the models run on their remaining inputs.</div>")
    st.write("")
    cols = st.columns(3)
    for col, (_, r) in zip(cols, fc.iterrows()):
        v, meas, base = r["Forecast (W/m²)"], r["Measured later (W/m²)"], r["Baseline (W/m²)"]
        col.markdown(f"<div class='glass fc'><div class='h'>{r['Horizon']}</div>{svg_sun(v/1000, 70) if v > 1 else svg_moon(70)}"
                     f"<div class='kicker' style='margin-top:4px'>MODEL FORECAST</div><div class='value'>{v:.0f} <small>W/m²</small></div>"
                     f"<div class='note'>for {r['Target time']:%d %b, %H:%M}</div><div style='margin-top:10px'>"
                     f"<span class='pill'>measured later {'—' if pd.isna(meas) else f'{meas:.0f}'}</span>"
                     f"<span class='pill'>baseline {'—' if pd.isna(base) else f'{base:.0f}'}</span></div></div>", unsafe_allow_html=True)
    section("Measured history and model forecasts", "🔮")
    hw = s[(s["timestamp"] >= issue - pd.Timedelta(hours=6)) & (s["timestamp"] <= issue)]
    af = s[(s["timestamp"] > issue) & (s["timestamp"] <= issue + pd.Timedelta(hours=3, minutes=30))]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hw["timestamp"], y=hw["ghi_pyr"], name="Measured history (model input)", line=dict(color=WHITE, width=2.5), hovertemplate="%{y:.0f} W/m²"))
    fig.add_trace(go.Scatter(x=af["timestamp"], y=af["ghi_pyr"], name="What actually happened (not used by the model)", line=dict(color=MUTED, width=2, dash="dot"), hovertemplate="%{y:.0f} W/m²"))
    fig.add_trace(go.Scatter(x=fc["Target time"], y=fc["Forecast (W/m²)"], name="MODEL FORECASTS (Track B)", mode="markers+text", text=fc["Horizon"],
                             textposition="top center", textfont=dict(color=YELLOW), marker=dict(size=16, color=YELLOW, line=dict(color=SURF, width=3)),
                             hovertemplate="%{text}: %{y:.0f} W/m²"))
    fig.add_vline(x=issue, line=dict(color=ORANGE, width=2)); fig.add_annotation(x=issue, y=0, yref="paper", text="issue time ", showarrow=False, font=dict(color=ORANGE), yshift=14, xanchor="right")
    st.plotly_chart(style_fig(fig, 440, "GHI (W/m²)", f"Time (training-clock labels, UTC{CLOCK_OFFSET_H:+g} h)"), config=PCONF, width="stretch")
    show = fc.drop(columns=["key"]).copy(); show["Issued"] = show["Issued"].dt.strftime("%Y-%m-%d %H:%M"); show["Target time"] = show["Target time"].dt.strftime("%Y-%m-%d %H:%M")
    st.dataframe(show.round(1), width="stretch", hide_index=True)
    section("Forecast accuracy — stored Stage 3B test metrics", "🏁")
    pop = "STANDARD" if mask == "standard" else "STRICT"
    refm = "P2_smart_persistence" if STN in VERIFIED else "P3_clim_scaled_persistence"
    mb = METRICS_B[(METRICS_B["eval_population"] == pop) & (METRICS_B["group"] == f"station:{STN}") & (METRICS_B["output"] != "raw")]
    want = {f"XGB__{mask}": f"XGBoost · {mask} (app model)", f"RF__{mask}": f"Random Forest · {mask}", f"Ridge__{mask}": f"Ridge · {mask}",
            refm: "Smart persistence" if refm.startswith("P2") else "Climatology-scaled persistence", "P1_persistence": "Persistence"}
    tb = mb[mb["model"].isin(want)].pivot_table(index="model", columns="horizon", values="RMSE")
    if len(tb):
        tb = tb[[h for h in HORIZONS if h in tb.columns]]
        fig = go.Figure()
        palette = [YELLOW, BLUE, ORANGE, "#b9a3ff", WHITE]
        for i, m in enumerate([m for m in want if m in tb.index]):
            fig.add_trace(go.Bar(x=[HLAB[h] for h in tb.columns], y=tb.loc[m].values, name=want[m], marker=dict(color=palette[i % 5], cornerradius=4),
                                 hovertemplate="%{y:.1f} W/m²"))
        st.plotly_chart(style_fig(fig, 360, "RMSE (W/m², daytime test)").update_layout(barmode="group", bargap=0.25, bargroupgap=0.08),
                        config=PCONF, width="stretch")
        html(f"<div class='note'>{pop} evaluation population for {STN}. Random Forest and Ridge are shown from stored results only; the app runs the XGBoost models.</div>")

else:   # ---------------------------------------------------------------- ABOUT
    hero("About", "SolarSense Pakistan", "How the platform works, what it uses and what its numbers mean")
    a, b = st.columns(2)
    with a:
        html(f"""<div class='glass'><h3>Data</h3><ul>
        <li>ESMAP 10-minute measurements for 9 Pakistani stations; target is pyranometer GHI (W/m²).</li>
        <li>Splits: training ≤ Apr 2016, validation May–Oct 2016, test Nov 2016 – Apr 2017.</li>
        <li>Verified coordinates (solar geometry used): {', '.join(VERIFIED)}.</li>
        <li>Unverified: {', '.join(s for s in STATIONS if s not in VERIFIED)} — no solar geometry; live weather uses the city centre only to pick a weather grid cell.</li>
        <li>Lahore pressure and all gust features are excluded, as decided in Stage 2.</li></ul></div>""")
        st.write("")
        html(f"""<div class='glass'><h3>Live data</h3><ul>
        <li>Weather from Open-Meteo (no key): temperature, humidity, wind in m/s, station-level pressure, cloud cover, rain.</li>
        <li>Hourly values are interpolated to 10-minute steps; rolling 1 h / 3 h features follow the Stage 2 definitions.</li>
        <li>Times are converted to the training clock (UTC{CLOCK_OFFSET_H:+g} h) before features are built.</li>
        <li>Live GHI is a model estimate. No live ground-truth GHI exists, so none is shown.</li></ul></div>""")
    with b:
        html("""<div class='glass'><h3>Models (original, not retrained)</h3><ul>
        <li><b>Track A — current estimation:</b> XGB__weather__standard, 41 features (station, time, solar geometry, weather).</li>
        <li><b>Track B — forecasting:</b> XGB__h10min / h1h / h3h, standard and strict, 54 features including QC-eligible past GHI.</li>
        <li>Post-processing as in training: negative values → 0; verified-station night → 0.</li>
        <li>Every forecast uses only data up to its issue time; later measurements are removed before the features are built.</li></ul></div>""")
        st.write("")
        html(f"""<div class='glass'><h3>Built-in checks</h3><ul>
        <li>Track A reproduces stored test predictions: max Δ {chkA['model']:.1e} W/m².</li>
        <li>Time and solar-geometry code matches Stage 2: max Δ {chkA['time']:.1e}.</li>
        <li>Track B pipeline is re-checked against stored forecasts for each station and model type you open.</li>
        <li>Metrics shown are the official stored Stage 3A/3B test results.</li></ul></div>""")
    html(f"<div class='note' style='margin-top:16px'>Project folder: {PROJECT_ROOT} · Stage 2 {RUNS['stage2']} · Stage 3A {RUNS['stage3a']} · Stage 3B {RUNS['stage3b']}</div>")

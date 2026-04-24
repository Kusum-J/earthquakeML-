
# ─── Standard Library ──────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

# ─── Core Data & Math ──────────────────────────────────────────────────────
import numpy as np
import pandas as pd

# ─── Visualization ─────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for all envs)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# ─── Machine Learning ──────────────────────────────────────────────────────
from sklearn.linear_model   import LogisticRegression
from sklearn.ensemble       import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing  import StandardScaler, LabelEncoder
from sklearn.model_selection import cross_val_score
from sklearn.metrics        import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    roc_curve, classification_report
)
from sklearn.inspection     import permutation_importance

# ─── Plotting style ────────────────────────────────────────────────────────
sns.set_theme(style="darkgrid", palette="muted")
PALETTE   = ["#2563EB", "#DC2626", "#16A34A", "#D97706"]
FIG_DIR   = ""

# ══════════════════════════════════════════════════════════════════════════
# SECTION 0 ── DATA LOADING
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "═"*65)
print("  SECTION 0 — DATA LOADING")
print("═"*65)

# ── 0a. Try loading the uploaded CSV first ─────────────────────────
USER_CSV = r"C:\Users\jorap\Downloads\Earthquake_Data (1).csv"

try:
    # Try comma-separated first, then whitespace-separated
    df_raw = pd.read_csv(USER_CSV, sep=',')
    if df_raw.shape[1] <= 1:
        df_raw = pd.read_csv(USER_CSV, sep=r'\s+', engine='python',
                             skiprows=1,
                             names=['date','time','latitude','longitude',
                                    'depth','magnitude','magt','nst',
                                    'gap','clo','rms','src','eventid'])
        # Combine date and time into one timestamp column
        df_raw['timestamp'] = df_raw['date'] + ' ' + df_raw['time']
        df_raw = df_raw.drop(columns=['date','time'])
    print(f"✅  Loaded user dataset  → {df_raw.shape[0]:,} rows, "
          f"{df_raw.shape[1]} columns")
    DATA_SOURCE = "user_upload"
except FileNotFoundError:
    print("⚠️  User CSV not found — generating realistic synthetic dataset …")
    DATA_SOURCE = "synthetic"
# ── 0b. Synthetic dataset (USGS-style) — used when upload is unavailable ──
if DATA_SOURCE == "synthetic":

    np.random.seed(42)
    N = 8_000   # number of synthetic earthquake events

    # Real seismic zones: Pacific Ring of Fire + Mediterranean + Himalayas
    zones = {
        "Pacific_NW"  : {"lat": (40, 50),  "lon": (-130, -120), "w": 0.25},
        "Japan"       : {"lat": (30, 45),  "lon": (130, 145),   "w": 0.20},
        "Indonesia"   : {"lat": (-10, 5),  "lon": (95, 140),    "w": 0.20},
        "Chile"       : {"lat": (-40, -15),"lon": (-75, -65),   "w": 0.15},
        "Turkey"      : {"lat": (36, 42),  "lon": (26, 44),     "w": 0.10},
        "California"  : {"lat": (32, 42),  "lon": (-124, -114), "w": 0.10},
    }

    zone_names = list(zones.keys())
    zone_weights = [zones[z]["w"] for z in zone_names]
    chosen_zones = np.random.choice(zone_names, size=N, p=zone_weights)

    lats, lons = [], []
    for z in chosen_zones:
        lat_lo, lat_hi = zones[z]["lat"]
        lon_lo, lon_hi = zones[z]["lon"]
        lats.append(np.random.uniform(lat_lo, lat_hi))
        lons.append(np.random.uniform(lon_lo, lon_hi))

    # Gutenberg–Richter magnitude distribution (exponential-ish)
    magnitudes = np.clip(np.random.exponential(scale=1.2, size=N) + 1.5, 1.5, 9.0)

    # Depth: shallow crust (<70 km) most common, some intermediate/deep
    depth_types = np.random.choice(["shallow","intermediate","deep"],
                                   size=N, p=[0.65, 0.25, 0.10])
    depths = np.where(depth_types=="shallow",
                      np.random.uniform(0,   70,  N),
             np.where(depth_types=="intermediate",
                      np.random.uniform(70,  300, N),
                      np.random.uniform(300, 700, N)))

    # Timestamps spanning 5 years with clustering (aftershock sequences)
    base_time  = pd.Timestamp("2019-01-01")
    time_range = pd.Timestamp("2024-01-01") - base_time
    raw_times  = [base_time + pd.Timedelta(seconds=int(s))
                  for s in np.random.uniform(0, time_range.total_seconds(), N)]
    timestamps = sorted(raw_times)

    df_raw = pd.DataFrame({
        "timestamp" : timestamps,
        "latitude"  : lats,
        "longitude" : lons,
        "depth"     : depths,
        "magnitude" : magnitudes,
        "region"    : chosen_zones,
    })
    print(f"✅  Synthetic dataset generated → {N:,} rows, "
          f"{df_raw.shape[1]} columns")

print(f"\n{'─'*50}")
print("First 5 rows:")
print(df_raw.head().to_string(index=False))
print(f"\nColumn dtypes:\n{df_raw.dtypes}")


# ══════════════════════════════════════════════════════════════════════════
# SECTION 1 ── DATA PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "═"*65)
print("  SECTION 1 — DATA PREPROCESSING")
print("═"*65)

df = df_raw.copy()

# ── 1a. Standardise column names ─────────────────────────────────────────
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Map common column name variants
col_map = {
    "time"     : "timestamp", "date"      : "timestamp",
    "lat"      : "latitude",  "lng"       : "longitude",
    "long"     : "longitude", "mag"       : "magnitude",
    "dep"      : "depth",     "place"     : "region",
    "location" : "region",
}
df.rename(columns={k: v for k, v in col_map.items() if k in df.columns},
          inplace=True)

print("Columns after normalisation:", df.columns.tolist())

# ── 1b. Parse timestamp ───────────────────────────────────────────────────
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
n_bad_ts = df["timestamp"].isna().sum()
print(f"  Unparseable timestamps removed : {n_bad_ts}")
df.dropna(subset=["timestamp"], inplace=True)
df.sort_values("timestamp", inplace=True)
df.reset_index(drop=True, inplace=True)

# ── 1c. Numeric coercion ──────────────────────────────────────────────────
for col in ["latitude", "longitude", "depth", "magnitude"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# ── 1d. Missing value report & imputation ────────────────────────────────
print("\nMissing values before imputation:")
print(df.isnull().sum()[df.isnull().sum() > 0].to_string() or "  None")

# Depth: median imputation (geologically reasonable)
if df["depth"].isna().any():
    df["depth"].fillna(df["depth"].median(), inplace=True)
    print("  → depth: filled with median")

# Magnitude: drop (target-related, must not impute)
before = len(df)
df.dropna(subset=["magnitude"], inplace=True)
print(f"  → rows dropped (missing magnitude): {before - len(df)}")

# Region: fill with 'Unknown'
if "region" in df.columns:
    df["region"].fillna("Unknown", inplace=True)
else:
    df["region"] = "Unknown"

# ── 1e. Sanity bounds ────────────────────────────────────────────────────
df = df[
    df["latitude"].between(-90,  90)  &
    df["longitude"].between(-180, 180) &
    df["depth"].between(0, 750)        &
    df["magnitude"].between(0, 10)
]
print(f"\nRows after cleaning: {len(df):,}")

# ── 1f. Time-based feature extraction ────────────────────────────────────
df["year"]        = df["timestamp"].dt.year
df["month"]       = df["timestamp"].dt.month
df["day_of_week"] = df["timestamp"].dt.dayofweek   # 0=Mon
df["hour"]        = df["timestamp"].dt.hour
df["day_of_year"] = df["timestamp"].dt.dayofyear
df["quarter"]     = df["timestamp"].dt.quarter

# Cyclical encoding (sine/cosine) — preserves circular nature of time
df["month_sin"]   = np.sin(2 * np.pi * df["month"]       / 12)
df["month_cos"]   = np.cos(2 * np.pi * df["month"]       / 12)
df["hour_sin"]    = np.sin(2 * np.pi * df["hour"]        / 24)
df["hour_cos"]    = np.cos(2 * np.pi * df["hour"]        / 24)
df["dow_sin"]     = np.sin(2 * np.pi * df["day_of_week"] / 7)
df["dow_cos"]     = np.cos(2 * np.pi * df["day_of_week"] / 7)

print("\nTime features extracted  ✓")


# ══════════════════════════════════════════════════════════════════════════
# SECTION 2 ── EXPLORATORY DATA ANALYSIS
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "═"*65)
print("  SECTION 2 — EXPLORATORY DATA ANALYSIS")
print("═"*65)

print(f"\nTotal events       : {len(df):,}")
print(f"Date range         : {df['timestamp'].min().date()} → "
      f"{df['timestamp'].max().date()}")
print(f"Magnitude  range   : {df['magnitude'].min():.1f} – "
      f"{df['magnitude'].max():.1f}")
print(f"Depth (km) range   : {df['depth'].min():.0f} – "
      f"{df['depth'].max():.0f}")
print(f"Events M ≥ 5.0     : {(df['magnitude'] >= 5.0).sum():,} "
      f"({(df['magnitude'] >= 5.0).mean()*100:.1f}%)")

# ── Figure 1: EDA Dashboard ───────────────────────────────────────────────
fig = plt.figure(figsize=(18, 14))
fig.suptitle("Earthquake EDA Dashboard", fontsize=18, fontweight="bold", y=0.98)
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# 2a — Magnitude distribution
ax1 = fig.add_subplot(gs[0, 0])
ax1.hist(df["magnitude"], bins=40, color=PALETTE[0], edgecolor="white", alpha=0.85)
ax1.axvline(5.0, color=PALETTE[1], lw=2, ls="--", label="M 5.0 threshold")
ax1.set_title("Magnitude Distribution")
ax1.set_xlabel("Magnitude")
ax1.set_ylabel("Event Count")
ax1.legend(fontsize=8)

# 2b — Depth distribution
ax2 = fig.add_subplot(gs[0, 1])
ax2.hist(df["depth"], bins=40, color=PALETTE[2], edgecolor="white", alpha=0.85)
ax2.set_title("Depth Distribution")
ax2.set_xlabel("Depth (km)")
ax2.set_ylabel("Event Count")

# 2c — Events by month (seasonality)
ax3 = fig.add_subplot(gs[0, 2])
monthly = df.groupby("month").size()
ax3.bar(monthly.index, monthly.values, color=PALETTE[3], edgecolor="white", alpha=0.85)
ax3.set_title("Monthly Event Frequency")
ax3.set_xlabel("Month")
ax3.set_ylabel("Event Count")
ax3.set_xticks(range(1, 13))
ax3.set_xticklabels(["J","F","M","A","M","J","J","A","S","O","N","D"])

# 2d — Monthly event count over time (time-series)
ax4 = fig.add_subplot(gs[1, :2])
ts_monthly = df.set_index("timestamp")["magnitude"].resample("ME").count()
ax4.plot(ts_monthly.index, ts_monthly.values, color=PALETTE[0], lw=1.5)
ax4.fill_between(ts_monthly.index, ts_monthly.values, alpha=0.2, color=PALETTE[0])
ax4.set_title("Monthly Event Frequency Over Time")
ax4.set_xlabel("Date")
ax4.set_ylabel("Events / Month")

# 2e — Region counts (top 10)
ax5 = fig.add_subplot(gs[1, 2])
top_regions = df["region"].value_counts().head(10)
ax5.barh(top_regions.index, top_regions.values, color=PALETTE[0], alpha=0.85)
ax5.set_title("Top Regions by Event Count")
ax5.set_xlabel("Events")
ax5.invert_yaxis()

# 2f — Magnitude vs Depth scatter (coloured by M ≥ 5)
ax6 = fig.add_subplot(gs[2, :2])
colors_scatter = df["magnitude"].apply(lambda m: PALETTE[1] if m >= 5 else "#93C5FD")
ax6.scatter(df["depth"], df["magnitude"], c=colors_scatter,
            alpha=0.3, s=6, rasterized=True)
ax6.axhline(5.0, color=PALETTE[1], lw=1.5, ls="--", label="M ≥ 5.0")
ax6.set_title("Depth vs Magnitude")
ax6.set_xlabel("Depth (km)")
ax6.set_ylabel("Magnitude")
ax6.legend(fontsize=8)

# 2g — Geographic scatter (mini-map)
ax7 = fig.add_subplot(gs[2, 2])
sig = df["magnitude"] >= 5.0
ax7.scatter(df.loc[~sig, "longitude"], df.loc[~sig, "latitude"],
            s=2, alpha=0.2, c="#93C5FD", label="< M5")
ax7.scatter(df.loc[sig,  "longitude"], df.loc[sig,  "latitude"],
            s=8, alpha=0.6, c=PALETTE[1], label="≥ M5")
ax7.set_title("Geographic Distribution")
ax7.set_xlabel("Longitude")
ax7.set_ylabel("Latitude")
ax7.legend(fontsize=7, markerscale=2)

plt.savefig(FIG_DIR + "fig1_eda_dashboard.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Figure 1 saved → fig1_eda_dashboard.png")


# ══════════════════════════════════════════════════════════════════════════
# SECTION 3 ── FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "═"*65)
print("  SECTION 3 — FEATURE ENGINEERING")
print("═"*65)

WINDOW_DAYS = 7         # look-back window for rolling statistics
MAG_THRESH  = 5.0       # significant event threshold

# ── 3a. Encode region ────────────────────────────────────────────────────
le = LabelEncoder()
df["region_enc"] = le.fit_transform(df["region"].astype(str))

# ── 3b. Rolling seismic features (per region, sorted by time) ────────────
#
#  For each event we compute features derived from the PAST window only
#  to avoid target leakage.  We use a groupby-apply pattern.

def rolling_features(group: pd.DataFrame) -> pd.DataFrame:
    """Add rolling temporal features within each region group."""
    region_val = group.name   # group.name holds the groupby key
    group = group.sort_values("timestamp").copy()
    # Convert timestamp to float seconds for rolling calculations
    group["ts_sec"] = group["timestamp"].astype(np.int64) // 1_000_000_000

    # Rolling 7-day event count (how many quakes in previous 7 days)
    group["roll_count_7d"] = (
        group["ts_sec"]
        .expanding()
        .apply(lambda x: np.sum(x >= x[-1] - WINDOW_DAYS*86400) - 1,
               raw=True)
    )

    # Rolling mean / max magnitude in past 7 days
    group["roll_mean_mag_7d"] = (
        group["magnitude"].expanding().mean().shift(1)
    )
    group["roll_max_mag_7d"] = (
        group["magnitude"].expanding().max().shift(1)
    )

    # Time since last event in this region (seconds)
    group["time_since_last"] = group["ts_sec"].diff().fillna(0)

    # Cumulative significant events in region
    group["cumul_sig_events"] = (group["magnitude"] >= MAG_THRESH).cumsum().shift(1).fillna(0)

    # Preserve region column explicitly
    group["region"] = region_val

    return group

print("  Computing rolling features per region …")
df = df.groupby("region", group_keys=False).apply(rolling_features)

# ── 3c. Haversine distance from nearest plate boundary ──────────────────
#  We approximate with 6 major "hotspot" reference points.
HOTSPOTS = np.array([
    [38.0, 142.0],   # Japan Trench
    [-5.0, 105.0],   # Sunda Trench (Indonesia)
    [-30.0, -70.0],  # Chile Trench
    [45.0, -125.0],  # Cascadia Subduction Zone
    [39.0, 35.0],    # Anatolian Fault (Turkey)
    [37.0, -119.0],  # San Andreas Fault (California)
])

def haversine_min(lat, lon, hotspots=HOTSPOTS):
    """Return distance (km) to the nearest hotspot."""
    R = 6371.0
    lat_r = np.radians(lat)
    lon_r = np.radians(lon)
    hs_lat = np.radians(hotspots[:, 0])
    hs_lon = np.radians(hotspots[:, 1])
    dlat = hs_lat - lat_r
    dlon = hs_lon - lon_r
    a = np.sin(dlat/2)**2 + np.cos(lat_r) * np.cos(hs_lat) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return (R * c).min()

df["dist_to_hotspot"] = df.apply(
    lambda r: haversine_min(r["latitude"], r["longitude"]), axis=1
)

# ── 3d. Define prediction target ─────────────────────────────────────────
#  TARGET: Will a M ≥ 5.0 event occur within a 5°×5° spatial grid cell
#          within the next 7 days from this event's timestamp?
#
#  We use spatial grid cells (5-degree bins) instead of named regions to
#  avoid near-100% positive rate caused by large region polygons.
#  A named region can span thousands of km — a 5° cell (~550 km) is more
#  discriminating and geophysically meaningful.

print("  Building prediction target (M≥5.0 in next 7 days, 5°×5° cell) …")

# Assign each event to a 5-degree lat/lon grid cell
df["grid_lat"] = (df["latitude"]  // 5).astype(int)
df["grid_lon"] = (df["longitude"] // 5).astype(int)
df["grid_cell"] = df["grid_lat"].astype(str) + "_" + df["grid_lon"].astype(str)

df["ts_sec"] = df["timestamp"].astype(np.int64) // 1_000_000_000
df_sorted = df.sort_values("timestamp").reset_index(drop=True)

# Build a fast lookup: for each grid cell, sorted array of (ts_sec, magnitude)
print("  Building spatial-temporal index …")
cell_data = {}
for cell, grp in df_sorted.groupby("grid_cell"):
    cell_data[cell] = grp[["ts_sec", "magnitude"]].values  # (N,2) array

def has_future_sig_event(ts, cell, window=WINDOW_DAYS*86400, thresh=MAG_THRESH):
    arr = cell_data.get(cell)
    if arr is None:
        return 0
    future = arr[(arr[:, 0] > ts) & (arr[:, 0] <= ts + window)]
    return int(np.any(future[:, 1] >= thresh)) if len(future) else 0

targets = [
    has_future_sig_event(row["ts_sec"], row["grid_cell"])
    for _, row in df_sorted.iterrows()
]

df_sorted["target"] = targets
df = df_sorted.copy()

pos_rate = df["target"].mean()
print(f"  Target class balance  : {pos_rate*100:.1f}% positive "
      f"(≥ 1 M5+ event in 5°×5° cell, next 7 days)")

FEATURE_COLS = [
    "latitude", "longitude", "depth", "magnitude",
    "year", "month", "day_of_week", "hour", "day_of_year", "quarter",
    "month_sin", "month_cos", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "region_enc", "grid_lat", "grid_lon",
    "roll_count_7d", "roll_mean_mag_7d", "roll_max_mag_7d",
    "time_since_last", "cumul_sig_events", "dist_to_hotspot",
]

# Drop rows with NaN features (first few rows from rolling lookback)
df_model = df[FEATURE_COLS + ["target"]].dropna().reset_index(drop=True)
print(f"  Modelling rows (after dropna): {len(df_model):,}")


# ══════════════════════════════════════════════════════════════════════════
# SECTION 4 ── TIME-AWARE TRAIN / TEST SPLIT
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "═"*65)
print("  SECTION 4 — TIME-AWARE TRAIN / TEST SPLIT")
print("═"*65)

# Use the last 20% of events (chronologically) as the test set.
# This prevents the model from seeing "future" data during training.
split_idx = int(len(df_model) * 0.80)
train_df  = df_model.iloc[:split_idx]
test_df   = df_model.iloc[split_idx:]

X_train = train_df[FEATURE_COLS].values
y_train = train_df["target"].values
X_test  = test_df[FEATURE_COLS].values
y_test  = test_df["target"].values

# Scale features (required for Logistic Regression; harmless for trees)
scaler  = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

print(f"  Train samples : {len(X_train):,}  "
      f"(pos rate {y_train.mean()*100:.1f}%)")
print(f"  Test  samples : {len(X_test):,}  "
      f"(pos rate {y_test.mean()*100:.1f}%)")


# ══════════════════════════════════════════════════════════════════════════
# SECTION 5 ── MODEL TRAINING & EVALUATION
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "═"*65)
print("  SECTION 5 — MODEL TRAINING & EVALUATION")
print("═"*65)

models = {
    "Logistic Regression" : LogisticRegression(
        max_iter=1000, C=1.0, class_weight="balanced", random_state=42
    ),
    "Random Forest" : RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_leaf=5,
        class_weight="balanced", n_jobs=-1, random_state=42
    ),
    "Gradient Boosting" : GradientBoostingClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, random_state=42
    ),
}

results = {}
trained_models = {}

for name, model in models.items():
    print(f"\n  ── {name} ──")

    # Use scaled data for LR, raw for tree-based models
    Xtr = X_train_s if "Logistic" in name else X_train
    Xte = X_test_s  if "Logistic" in name else X_test

    model.fit(Xtr, y_train)
    trained_models[name] = (model, Xtr, Xte)

    y_pred      = model.predict(Xte)
    y_prob      = model.predict_proba(Xte)[:, 1]

    acc  = accuracy_score (y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score   (y_test, y_pred, zero_division=0)
    f1   = f1_score       (y_test, y_pred, zero_division=0)
    auc  = roc_auc_score  (y_test, y_prob)

    results[name] = {
        "Accuracy" : acc, "Precision": prec, "Recall": rec,
        "F1"       : f1,  "ROC-AUC"  : auc,
        "y_prob"   : y_prob, "y_pred": y_pred
    }

    print(f"    Accuracy  : {acc:.4f}")
    print(f"    Precision : {prec:.4f}")
    print(f"    Recall    : {rec:.4f}")
    print(f"    F1 Score  : {f1:.4f}")
    print(f"    ROC-AUC   : {auc:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['No M5+','M5+'])}")

# ── Summary table ─────────────────────────────────────────────────────────
metrics_df = pd.DataFrame(
    {m: {k: v for k, v in r.items() if k not in ("y_prob","y_pred")}
     for m, r in results.items()}
).T.round(4)

print("\n" + "="*55)
print("  MODEL COMPARISON SUMMARY")
print("="*55)
print(metrics_df.to_string())
best_model_name = metrics_df["ROC-AUC"].idxmax()
print(f"\n  ✅  Best model by ROC-AUC: {best_model_name}")


# ══════════════════════════════════════════════════════════════════════════
# SECTION 6 ── VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "═"*65)
print("  SECTION 6 — VISUALISATIONS")
print("═"*65)

# ── Figure 2: Model Evaluation Dashboard ─────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Model Evaluation Dashboard", fontsize=16, fontweight="bold")

metric_names = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]

# 6a — Bar chart comparison
ax = axes[0, 0]
x   = np.arange(len(metric_names))
w   = 0.25
for i, (name, color) in enumerate(zip(models.keys(), PALETTE)):
    vals = [results[name][m] for m in metric_names]
    ax.bar(x + i*w, vals, width=w, label=name, color=color, alpha=0.85)
ax.set_xticks(x + w)
ax.set_xticklabels(metric_names, rotation=15, ha="right", fontsize=8)
ax.set_ylim(0, 1.05)
ax.set_title("Metric Comparison (All Models)")
ax.legend(fontsize=7)
ax.set_ylabel("Score")

# 6b, 6c, 6d — ROC curves + Confusion Matrices
roc_ax  = axes[0, 1]
cm_axes = [axes[0, 2], axes[1, 0], axes[1, 1]]

for i, (name, color) in enumerate(zip(models.keys(), PALETTE)):
    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, results[name]["y_prob"])
    auc_val = results[name]["ROC-AUC"]
    roc_ax.plot(fpr, tpr, lw=2, color=color,
                label=f"{name} (AUC={auc_val:.3f})")

    # Confusion matrix
    cm = confusion_matrix(y_test, results[name]["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                ax=cm_axes[i], cbar=False,
                xticklabels=["No M5+", "M5+"],
                yticklabels=["No M5+", "M5+"])
    cm_axes[i].set_title(f"Confusion Matrix\n{name}", fontsize=9)
    cm_axes[i].set_xlabel("Predicted")
    cm_axes[i].set_ylabel("Actual")

roc_ax.plot([0,1],[0,1], "k--", lw=1, label="Random (AUC=0.5)")
roc_ax.set_xlabel("False Positive Rate")
roc_ax.set_ylabel("True Positive Rate")
roc_ax.set_title("ROC Curves")
roc_ax.legend(fontsize=7, loc="lower right")

# 6e — Probability distribution (best model)
prob_ax = axes[1, 2]
best_probs = results[best_model_name]["y_prob"]
prob_ax.hist(best_probs[y_test==0], bins=30, alpha=0.65, color=PALETTE[0],
             label="Actual No M5+", density=True)
prob_ax.hist(best_probs[y_test==1], bins=30, alpha=0.65, color=PALETTE[1],
             label="Actual M5+", density=True)
prob_ax.axvline(0.5, color="black", ls="--", lw=1.5, label="Threshold 0.5")
prob_ax.set_title(f"Predicted Probability Distribution\n({best_model_name})")
prob_ax.set_xlabel("Predicted Probability of M5+")
prob_ax.set_ylabel("Density")
prob_ax.legend(fontsize=7)

plt.tight_layout()
plt.savefig(FIG_DIR + "fig2_model_evaluation.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Figure 2 saved → fig2_model_evaluation.png")

# ── Figure 3: Feature Importance ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle("Feature Importance Analysis", fontsize=15, fontweight="bold")

# Random Forest built-in importance
rf_model = trained_models["Random Forest"][0]
importances = pd.Series(rf_model.feature_importances_, index=FEATURE_COLS)
top20 = importances.nlargest(20).sort_values()

axes[0].barh(top20.index, top20.values, color=PALETTE[0], alpha=0.85)
axes[0].set_title("Random Forest — Feature Importance\n(MDI / Gini)")
axes[0].set_xlabel("Importance Score")

# Gradient Boosting importance
gb_model = trained_models["Gradient Boosting"][0]
gb_imp = pd.Series(gb_model.feature_importances_, index=FEATURE_COLS)
top20_gb = gb_imp.nlargest(20).sort_values()

axes[1].barh(top20_gb.index, top20_gb.values, color=PALETTE[2], alpha=0.85)
axes[1].set_title("Gradient Boosting — Feature Importance")
axes[1].set_xlabel("Importance Score")

plt.tight_layout()
plt.savefig(FIG_DIR + "fig3_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Figure 3 saved → fig3_feature_importance.png")

# ── Figure 4: Seismic Activity Heatmap ───────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Seismic Activity Heatmap", fontsize=15, fontweight="bold")

# All events
h1, xedge, yedge = np.histogram2d(
    df["longitude"], df["latitude"], bins=80,
    range=[[-180,180],[-90,90]]
)
axes[0].imshow(h1.T, origin="lower", extent=[-180,180,-90,90],
               aspect="auto", cmap="YlOrRd", interpolation="gaussian")
axes[0].set_title("Event Density (All Magnitudes)")
axes[0].set_xlabel("Longitude")
axes[0].set_ylabel("Latitude")
fig.colorbar(axes[0].images[0], ax=axes[0], label="Event Count")

# Significant events only (M ≥ 5.0)
sig_df = df[df["magnitude"] >= 5.0]
h2, _, _ = np.histogram2d(
    sig_df["longitude"], sig_df["latitude"], bins=80,
    range=[[-180,180],[-90,90]]
)
axes[1].imshow(h2.T, origin="lower", extent=[-180,180,-90,90],
               aspect="auto", cmap="YlOrRd", interpolation="gaussian")
axes[1].set_title("Event Density (M ≥ 5.0 Only)")
axes[1].set_xlabel("Longitude")
axes[1].set_ylabel("Latitude")
fig.colorbar(axes[1].images[0], ax=axes[1], label="Event Count")

plt.tight_layout()
plt.savefig(FIG_DIR + "fig4_seismic_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Figure 4 saved → fig4_seismic_heatmap.png")

# ── Figure 5: Risk score time-series (best model) ─────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
fig.suptitle(f"Predicted Risk Score Over Time ({best_model_name})",
             fontsize=14, fontweight="bold")

test_times = df.iloc[split_idx : split_idx + len(y_test)]["timestamp"].values
best_probs = results[best_model_name]["y_prob"]

axes[0].plot(test_times, best_probs, lw=0.8, color=PALETTE[0], alpha=0.7,
             label="Predicted M5+ Risk")
axes[0].axhline(0.5, color=PALETTE[1], ls="--", lw=1.5, label="Decision Threshold")
axes[0].fill_between(test_times, best_probs, 0.5,
                     where=best_probs >= 0.5, alpha=0.2, color=PALETTE[1])
axes[0].set_ylabel("P(M≥5.0 in next 7 days)")
axes[0].set_ylim(-0.05, 1.05)
axes[0].legend(fontsize=8)

axes[1].scatter(test_times, y_test, s=4, c=[PALETTE[1] if y else PALETTE[0]
                                             for y in y_test], alpha=0.4)
axes[1].set_ylabel("Actual Label")
axes[1].set_xlabel("Date")
axes[1].set_yticks([0, 1])
axes[1].set_yticklabels(["No M5+", "M5+"])

plt.tight_layout()
plt.savefig(FIG_DIR + "fig5_risk_timeseries.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Figure 5 saved → fig5_risk_timeseries.png")


# ══════════════════════════════════════════════════════════════════════════
# SECTION 7 ── INFERENCE: SAMPLE RISK SCORES
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "═"*65)
print("  SECTION 7 — SAMPLE PROBABILISTIC RISK SCORES (last 10 events)")
print("═"*65)

best_mdl, _, Xte_best = trained_models[best_model_name]
probs = best_mdl.predict_proba(Xte_best)[:, 1]

display_cols = [c for c in ["region", "grid_cell"] if c in test_df.columns] + FEATURE_COLS[:4]
sample = test_df.tail(10)[display_cols].copy()
sample["risk_score_%"] = (probs[-10:] * 100).round(1)
sample["risk_label"] = sample["risk_score_%"].apply(
    lambda p: "🔴 HIGH" if p >= 60 else ("🟡 MEDIUM" if p >= 35 else "🟢 LOW")
)
print(sample.to_string(index=False))

print("""
  ⚠️  REMINDER: These scores represent RELATIVE RISK estimates based on
      historical seismic patterns — not deterministic predictions.
      Earthquake forecasting carries fundamental uncertainties.
""")


# ══════════════════════════════════════════════════════════════════════════
# SECTION 8 ── SUGGESTIONS FOR IMPROVEMENT
# ══════════════════════════════════════════════════════════════════════════
#print("═"*65)
#print("  SECTION 8 — SUGGESTIONS FOR IMPROVEMENT")
#print("═"*65)
'''
print("""
  1. DATA
     • Incorporate USGS real-time feeds via API (earthquake.usgs.gov)
     • Add fault-line proximity as a geospatial feature
     • Include GPS surface deformation data (InSAR, GNSS)
     • Add ocean temperature anomalies (ENSO) for subduction zones

  2. MODELLING
     • Use LSTM / Transformer for long-range temporal dependencies
     • Explore Hawkes Process (self-exciting point process) — the
       gold standard for aftershock sequence modelling
     • Apply Isotonic Calibration to align predicted probabilities
       with observed frequencies (calibration curves)
     • Bayesian Neural Networks for uncertainty quantification

  3. EVALUATION
     • Brier Score for probabilistic forecast quality
     • Reliability diagrams (calibration plots)
     • Spatial cross-validation (leave-region-out)

  4. DEPLOYMENT
     • Wrap as a REST API (FastAPI) with region + time inputs
     • Build a real-time dashboard (Streamlit / Grafana)
     • Retrain weekly with fresh USGS data

  5. SCIENTIFIC
     • Collaborate with seismologists for domain-informed features
     • Study ETAS (Epidemic Type Aftershock Sequence) models
     • Reference: Ogata (1988), Jordan et al. (2011 CSEP)
""")
'''
print("  ✅  Pipeline complete! All figures saved to /mnt/user-data/outputs/")
print("═"*65)

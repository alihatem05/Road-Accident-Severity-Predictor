import pandas as pd
import numpy as np
from astral import LocationInfo
from astral.sun import sun
from pathlib import Path
import pytz

RANDOM_STATE = 42
DATA_PATH = "Road Accidents.xlsx"
TARGET_COL = "casualty_severity"


# -----------------------------
# 1) Load + Column Name Normalization
# -----------------------------
df = pd.read_excel(DATA_PATH)

df.columns = (
    df.columns.astype(str)
    .str.strip()
    .str.lower()
    .str.replace(" ", "_", regex=True)
    .str.replace(r"[^a-z0-9_]", "", regex=True)
)

print("Shape:", df.shape)
print(df.head())


# -----------------------------
# 2) Data Profiling
# -----------------------------
def profile_dataframe(df: pd.DataFrame, target_col: str | None = None, top_n_unique: int = 15) -> None:
    print("\n==============================")
    print("📌 DATA PROFILING SUMMARY")
    print("==============================\n")

    missing = df.isna().mean().sort_values(ascending=False)
    print("Missing values (Top 15):")
    print(missing.head(15))

    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if target_col in num_cols:
        num_cols.remove(target_col)

    print("\nNumeric columns describe:")
    if num_cols:
        print(df[num_cols].describe().T)
    else:
        print("No numeric columns found.")

    cat_cols = df.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()
    if target_col in cat_cols:
        cat_cols.remove(target_col)

    print("\nCategorical columns describe:")
    if cat_cols:
        print(df[cat_cols].describe().T)
    else:
        print("No categorical columns found.")

    print("\nCategorical Unique Values (Top preview) + Whitespace check:")
    issues = []
    for col in cat_cols:
        vals = df[col].dropna().astype(str)
        uniq = vals.unique()
        preview = uniq[:top_n_unique]

        leading = vals.str.startswith(" ").any()
        trailing = vals.str.endswith(" ").any()

        stripped_unique = vals.str.strip().nunique()
        raw_unique = vals.nunique()
        space_dupes = stripped_unique < raw_unique

        issues.append(
            {
                "feature": col,
                "raw_unique": raw_unique,
                "stripped_unique": stripped_unique,
                "leading_spaces": leading,
                "trailing_spaces": trailing,
                "space_duplicates": space_dupes,
                "preview": list(preview),
            }
        )

    issues_df = pd.DataFrame(issues).sort_values(
        ["space_duplicates", "raw_unique"], ascending=[False, False]
    )
    print(issues_df)


profile_dataframe(df, target_col=TARGET_COL, top_n_unique=12)
print("\nDF.INFO()")
df.info()


# -----------------------------
# 3) Duplicates + Structure sanity
# -----------------------------
before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
after = len(df)
print("\nExact duplicates removed:", before - after)
print("Shape after:", df.shape)

if "reference_number" in df.columns:
    dup_ref = df["reference_number"].duplicated().sum()
    print("Rows with duplicated reference_number:", dup_ref)

df = df.copy()


# -----------------------------
# 4) Time Validation + Time Features
# -----------------------------
if "accident_date" in df.columns:
    df["accident_date"] = pd.to_datetime(df["accident_date"], errors="coerce")

if "time_24hr" in df.columns:
    df["time_24hr"] = pd.to_numeric(df["time_24hr"], errors="coerce")

    t = df["time_24hr"]
    hh = (t // 100)
    mm = (t % 100)
    bad_time_mask = (hh < 0) | (hh > 23) | (mm < 0) | (mm > 59)
    bad_time_rate = bad_time_mask.mean()
    print("\nBad time rate:", bad_time_rate)

    df.loc[bad_time_mask, "time_24hr"] = np.nan


def time_int_to_hhmm(val) -> str | float:
    if pd.isna(val):
        return np.nan
    val = int(val)
    hh = val // 100
    mm = val % 100
    return f"{hh:02d}:{mm:02d}"


if "time_24hr" in df.columns and "accident_date" in df.columns:
    df["time_str"] = df["time_24hr"].apply(time_int_to_hhmm)

    df["accident_datetime"] = pd.to_datetime(
        df["accident_date"].dt.date.astype("string") + " " + df["time_str"].astype("string"),
        errors="coerce",
    )

    df["hour"] = df["accident_datetime"].dt.hour
    df["day_of_week"] = df["accident_datetime"].dt.dayofweek
    df["month"] = df["accident_datetime"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype("int8")

    bins = [-1, 5, 11, 16, 20, 23]
    labels = ["night", "morning", "afternoon", "evening", "late_night"]
    df["day_period"] = pd.cut(df["hour"], bins=bins, labels=labels)

    bad_dt = df["accident_datetime"].isna().mean()
    print("accident_datetime NaT rate:", bad_dt)

LEEDS = LocationInfo(
    name="Leeds",
    region="UK",
    timezone="Europe/London",
    latitude=53.8008,
    longitude=-1.5491
)
leeds_tz = pytz.timezone(LEEDS.timezone)

def compute_is_daylight(dt):
    if pd.isna(dt):
        return np.nan
    dt_local = leeds_tz.localize(dt) if dt.tzinfo is None else dt.astimezone(leeds_tz)
    s = sun(LEEDS.observer, date=dt_local.date(), tzinfo=leeds_tz)
    return int(s["sunrise"] <= dt_local <= s["sunset"])

if "accident_datetime" in df.columns:
    df["is_daylight"] = df["accident_datetime"].apply(compute_is_daylight)
    df["is_darkness"] = df["is_daylight"].apply(lambda x: np.nan if pd.isna(x) else 1 - x)


# -----------------------------
# 5) Domain Feature Engineering
# -----------------------------
if "lighting_conditions" in df.columns:
    lc = df["lighting_conditions"].astype("string")
    df["is_dark"] = lc.str.contains("darkness", case=False, na=False).astype("int8")
    df["street_lights_present"] = lc.str.contains("street lights present", case=False, na=False).astype("int8")
    df["street_lights_unlit"] = lc.str.contains("unlit", case=False, na=False).astype("int8")

if "road_surface" in df.columns:
    rs = df["road_surface"].astype("string")
    df["road_not_dry"] = rs.str.lower().ne("dry").fillna(False).astype("int8")

if "weather_conditions" in df.columns:
    wt = df["weather_conditions"].astype("string").str.lower().fillna("")
    adverse_keywords = ["rain", "snow", "fog", "high winds", "storm", "wind"]
    df["weather_adverse"] = wt.apply(lambda x: int(any(k in x for k in adverse_keywords))).astype("int8")

for needed in ["is_dark", "road_not_dry", "weather_adverse"]:
    if needed not in df.columns:
        df[needed] = 0

df["adverse_condition_score"] = (df["is_dark"] + df["road_not_dry"] + df["weather_adverse"]).astype("int8")


# -----------------------------
# 6) Ordinal Encoding
# -----------------------------
if TARGET_COL in df.columns:
    severity_map = {"slight": 0, "serious": 1, "fatal": 2}
    df[TARGET_COL] = (
        df[TARGET_COL]
        .astype("string")
        .str.strip()
        .str.lower()
        .map(severity_map)
    )

    before_t = len(df)
    df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    after_t = len(df)
    print("\nRows dropped due to missing/unmapped target:", before_t - after_t)

if "1st_road_class" in df.columns:
    rc = df["1st_road_class"].astype("string").str.strip()

    road_class_map = {
        "motorway": 4,
        "a(m)": 3,
        "a": 3,
        "b": 2,
        "unclassified": 1,
    }
    df["road_class_ord"] = rc.str.lower().map(road_class_map).astype("float32")


# -----------------------------
# 7) Explicit Categorical dtype conversion (after cleaning & feature creation)
# -----------------------------
cat_candidates = df.select_dtypes(include=["object", "string"]).columns.tolist()
for col in cat_candidates:
    df[col] = df[col].astype("category")


# -----------------------------
# 8) Reduce numeric dtypes
# -----------------------------
int_cols = df.select_dtypes(include=["int64", "int32", "int16"]).columns
for col in int_cols:
    df[col] = pd.to_numeric(df[col], downcast="integer")

float_cols = df.select_dtypes(include=["float64", "float32"]).columns
for col in float_cols:
    df[col] = pd.to_numeric(df[col], downcast="float")


# -----------------------------
# 9) Build modeling dataframe
# -----------------------------
drop_cols = []
for c in ["reference_number", "accident_date", "time_24hr", "time_str", "accident_datetime"]:
    if c in df.columns:
        drop_cols.append(c)

df_model = df.drop(columns=drop_cols)

print("\nFinal shape:", df_model.shape)
print("Target distribution:")
print(df_model[TARGET_COL].value_counts(normalize=True))

X = df_model.drop(columns=[TARGET_COL])
y = df_model[TARGET_COL]




out_dir = Path("output")
out_dir.mkdir(parents=True, exist_ok=True)

df_model.to_csv(out_dir / "df_model.csv", index=False)
df.to_csv(out_dir / "df_full_enriched.csv", index=False)

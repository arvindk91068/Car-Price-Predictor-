# ============================================================
#  Car Price Predictor — Used Car Price Intelligence Platform
#  Single-file production-style Streamlit application
# ============================================================

from __future__ import annotations

import logging
import os
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from werkzeug.security import check_password_hash, generate_password_hash


# ============================================================
#  1. CONFIGURATION
# ============================================================

APP_NAME = "Car Price Predictor"

DATA_PATH = Path(os.getenv("CAR_DATA_PATH", "quikr_car_cleaned.csv"))
DB_PATH = Path(os.getenv("APP_DB_PATH", "car_price_predictor.db"))

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
CURRENT_YEAR = datetime.now().year

REQUIRED_COLUMNS = ["name", "company", "year", "kms_driven", "fuel_type", "price"]
CATEGORICAL_FEATURES = ["name", "company", "fuel_type", "brand_tier"]
NUMERICAL_FEATURES = ["car_age", "kms_driven", "kms_per_year", "log_kms"]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

RARE_MODEL_THRESHOLD = 4
PRICE_LOWER_Q, PRICE_UPPER_Q = 0.01, 0.99
MAX_KMS = 600_000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
)
logger = logging.getLogger(APP_NAME)


# ============================================================
#  2. DATABASE LAYER
# ============================================================

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT    NOT NULL,
    email         TEXT    UNIQUE NOT NULL,
    password_hash TEXT    NOT NULL,
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS predictions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    user_email      TEXT    NOT NULL,
    company         TEXT,
    model_name      TEXT,
    year            INTEGER,
    kms_driven      REAL,
    fuel_type       TEXT,
    predicted_price REAL,
    price_low       REAL,
    price_high      REAL,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT,
    email      TEXT,
    subject    TEXT,
    message    TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_pred_user ON predictions(user_email);
"""


class Database:
    """Thin, safe SQLite wrapper (context-managed, transaction-safe)."""

    def __init__(self, path: Path) -> None:
        self.path = str(path)

    @contextmanager
    def connection(self):
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connection() as conn:
            conn.executescript(SCHEMA_SQL)
        logger.info("Database schema ready at %s", self.path)

    def create_user(self, name: str, email: str, password: str) -> tuple[bool, str]:
        try:
            with self.connection() as conn:
                conn.execute(
                    "INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)",
                    (name.strip(), email.strip().lower(), generate_password_hash(password)),
                )
            return True, "Account created successfully."
        except sqlite3.IntegrityError:
            return False, "This email address is already registered."

    def authenticate(self, email: str, password: str) -> tuple[bool, Optional[str], Optional[str]]:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT name, email, password_hash FROM users WHERE email = ?",
                (email.strip().lower(),),
            ).fetchone()

        if row and check_password_hash(row["password_hash"], password):
            return True, row["name"], row["email"]
        return False, None, None

    def save_prediction(self, payload: dict) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO predictions
                    (user_email, company, model_name, year, kms_driven,
                     fuel_type, predicted_price, price_low, price_high)
                VALUES (:user_email, :company, :model_name, :year, :kms_driven,
                        :fuel_type, :predicted_price, :price_low, :price_high)
                """,
                payload,
            )

    def fetch_predictions(self, email: str, limit: int = 100) -> pd.DataFrame:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT created_at, company, model_name, year, kms_driven,
                       fuel_type, predicted_price, price_low, price_high
                FROM predictions
                WHERE user_email = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (email, limit),
            ).fetchall()
        return pd.DataFrame([dict(r) for r in rows])

    def clear_predictions(self, email: str) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM predictions WHERE user_email = ?", (email,))

    def save_message(self, name: str, email: str, subject: str, message: str) -> None:
        with self.connection() as conn:
            conn.execute(
                "INSERT INTO messages (name, email, subject, message) VALUES (?, ?, ?, ?)",
                (name.strip(), email.strip().lower(), subject.strip(), message.strip()),
            )


db = Database(DB_PATH)


# ============================================================
#  3. UTILITIES
# ============================================================

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[a-zA-Z]{2,}$")


def is_valid_email(email: str) -> bool:
    return bool(EMAIL_RE.match(email.strip()))


def password_strength(password: str) -> tuple[int, str]:
    score = 0
    if len(password) >= 8:
        score += 1
    if re.search(r"[A-Z]", password):
        score += 1
    if re.search(r"[a-z]", password):
        score += 1
    if re.search(r"\d", password):
        score += 1
    if re.search(r"[^A-Za-z0-9]", password):
        score += 1

    score = min(score, 4)
    labels = {0: "Very weak", 1: "Weak", 2: "Fair", 3: "Strong", 4: "Very strong"}
    return score, labels[score]


def format_inr(amount: float) -> str:
    amount = round(float(amount))
    negative = amount < 0
    digits = str(abs(int(amount)))

    if len(digits) <= 3:
        formatted = digits
    else:
        last3, rest = digits[-3:], digits[:-3]
        chunks = []
        while len(rest) > 2:
            chunks.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            chunks.insert(0, rest)
        formatted = ",".join(chunks) + "," + last3

    return ("-" if negative else "") + "₹" + formatted


def safe_rerun() -> None:
    st.rerun()


# ============================================================
#  4. DATA LAYER
# ============================================================

@st.cache_data(show_spinner=False)
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    for col in ("year", "kms_driven", "price"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ("name", "company", "fuel_type"):
        df[col] = df[col].astype(str).str.strip()

    df = df.dropna(subset=REQUIRED_COLUMNS)
    df = df[(df["price"] > 0) & (df["year"].between(1990, CURRENT_YEAR))]

    lower, upper = df["price"].quantile([PRICE_LOWER_Q, PRICE_UPPER_Q])
    df = df[(df["price"] >= lower) & (df["price"] <= upper)]
    df = df[(df["kms_driven"] >= 0) & (df["kms_driven"] <= MAX_KMS)]

    df = df.drop_duplicates().reset_index(drop=True)
    logger.info("Dataset loaded: %s rows", f"{len(df):,}")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["car_age"] = (CURRENT_YEAR - out["year"]).clip(lower=0)

    out["brand"] = out["name"].str.split().str[0].str.lower()

    counts = out["name"].value_counts()
    rare = counts[counts < RARE_MODEL_THRESHOLD].index
    out["name"] = out["name"].where(~out["name"].isin(rare), "other")

    age_safe = out["car_age"].replace(0, 1)
    out["kms_per_year"] = out["kms_driven"] / age_safe
    out["log_kms"] = np.log1p(out["kms_driven"])

    premium = {"bmw", "mercedes", "mercedes-benz", "audi", "jaguar", "volvo",
               "land", "lexus", "porsche", "mini", "jeep"}
    out["brand_tier"] = np.where(out["brand"].isin(premium), "premium", "mass")

    return out


# ============================================================
#  5. MODEL LAYER
# ============================================================

@dataclass
class ModelBundle:
    pipeline: Pipeline
    best_name: str
    leaderboard: pd.DataFrame
    metrics: dict
    feature_importance: pd.DataFrame
    residual_std: float
    test_actual: np.ndarray = field(repr=False, default=None)
    test_pred: np.ndarray = field(repr=False, default=None)
    trained_at: str = ""


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERICAL_FEATURES),
        ],
        sparse_threshold=0.0,
        remainder="drop",
    )


def wrap_target(estimator):
    return TransformedTargetRegressor(
        regressor=estimator,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )


def extract_feature_importance(pipeline: Pipeline) -> pd.DataFrame:
    try:
        pre = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["model"].regressor_
        if not hasattr(model, "feature_importances_"):
            return pd.DataFrame(columns=["feature", "importance"])
        names = pre.get_feature_names_out()
        return (
            pd.DataFrame({"feature": names, "importance": model.feature_importances_})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
    except Exception as exc:
        logger.warning("Feature importance unavailable: %s", exc)
        return pd.DataFrame(columns=["feature", "importance"])


def train_bundle(df: pd.DataFrame) -> ModelBundle:
    data = engineer_features(df)
    X, y = data[FEATURE_COLUMNS], data["price"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    candidates = {
        "Random Forest": RandomForestRegressor(
            n_estimators=400, min_samples_leaf=1, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=4, random_state=RANDOM_STATE
        ),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.06, random_state=RANDOM_STATE
        ),
    }

    rows, best_name, best_r2, best_pipe = [], None, -np.inf, None

    for name, estimator in candidates.items():
        pipe = Pipeline(
            [("preprocessor", build_preprocessor()), ("model", wrap_target(estimator))]
        )
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

        cv = cross_val_score(
            pipe, X_train, y_train,
            cv=KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
            scoring="r2", n_jobs=-1,
        ).mean()

        rows.append({
            "Model": name,
            "R² (test)": round(r2, 4),
            "R² (CV mean)": round(cv, 4),
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2),
        })

        if r2 > best_r2:
            best_name, best_r2, best_pipe = name, r2, pipe

    leaderboard = pd.DataFrame(rows).sort_values("R² (test)", ascending=False).reset_index(drop=True)

    holdout_pred = best_pipe.predict(X_test)
    residuals = y_test - holdout_pred

    final_pipe = Pipeline(
        [("preprocessor", build_preprocessor()),
         ("model", wrap_target(candidates[best_name]))]
    )
    final_pipe.fit(X, y)

    metrics = {
        "r2": float(r2_score(y_test, holdout_pred)),
        "mae": float(mean_absolute_error(y_test, holdout_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, holdout_pred))),
        "mape": float(np.mean(np.abs(residuals / y_test)) * 100),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }

    logger.info("Best model: %s | R²=%.4f | MAE=%.0f", best_name, metrics["r2"], metrics["mae"])

    return ModelBundle(
        pipeline=final_pipe,
        best_name=best_name,
        leaderboard=leaderboard,
        metrics=metrics,
        feature_importance=extract_feature_importance(final_pipe),
        residual_std=float(np.std(residuals)),
        test_actual=y_test,
        test_pred=holdout_pred,
        trained_at=datetime.now().strftime("%d %b %Y, %H:%M"),
    )


@st.cache_resource(show_spinner=False)
def get_model_bundle() -> ModelBundle:
    return train_bundle(load_data(str(DATA_PATH)))


# ============================================================
#  6. STYLING
# ============================================================

def inject_styles() -> None:
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, sans-serif;
    }

    .stApp {
        background:
            radial-gradient(1200px 600px at 10% -10%, #1e3a8a33 0%, transparent 60%),
            radial-gradient(900px 500px at 100% 0%, #7c3aed26 0%, transparent 55%),
            linear-gradient(160deg, #060d1a 0%, #0b1526 45%, #0f1c33 100%);
        color: #e8eefb;
    }

    .block-container {
        max-width: 1280px;
        padding-top: 1.4rem;
        padding-bottom: 110px;
    }

    #MainMenu, footer, header { visibility: hidden; }

    /* ---------- HERO ---------- */
    .hero {
        background: linear-gradient(120deg, rgba(37,99,235,.18), rgba(124,58,237,.14));
        border: 1px solid #1e3a8a66;
        border-radius: 22px;
        padding: 28px 32px;
        margin-bottom: 24px;
        backdrop-filter: blur(12px);
        box-shadow: 0 18px 50px rgba(0,0,0,.35);
    }
    .hero-title {
        font-size: 42px; font-weight: 800; letter-spacing: -1.5px;
        color: #ffffff; margin: 0; line-height: 1.1;
    }

    /* ---------- SECTION ---------- */
    .section-title {
        font-size: 24px; font-weight: 800; color: #ffffff;
        margin: 26px 0 14px 0; letter-spacing: -.4px;
    }
    .section-sub { color:#8ba0bf; font-size: 14px; margin-top:-8px; margin-bottom:16px; }

    /* ---------- CARDS ---------- */
    .glass {
        background: linear-gradient(145deg, rgba(16,26,45,.92), rgba(21,32,54,.78));
        border: 1px solid #24344f;
        border-radius: 18px;
        padding: 22px;
        box-shadow: 0 12px 34px rgba(0,0,0,.28);
        transition: transform .18s ease, border-color .18s ease;
        height: 100%;
    }
    .glass:hover { transform: translateY(-3px); border-color:#3b82f688; }

    .service-icon { font-size: 30px; }
    .service-title { font-size: 18px; font-weight: 750; color:#fff; margin: 10px 0 6px; }
    .service-text { color:#9fb3d1; font-size: 14px; line-height: 1.6; }

    /* ---------- METRICS ---------- */
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(16,26,45,.95), rgba(26,38,62,.82));
        border: 1px solid #24344f;
        border-radius: 16px;
        padding: 16px 18px;
        box-shadow: 0 10px 28px rgba(0,0,0,.25);
    }
    [data-testid="stMetricValue"] { color:#60a5fa; font-weight: 800; }
    [data-testid="stMetricLabel"] { color:#8ba0bf; }

    /* ---------- INPUTS ---------- */
    label { color:#cbd8ec !important; font-weight: 600 !important; font-size: 14px !important; }
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    div[data-baseweb="textarea"] > div {
        background-color: #101a2e !important;
        border: 1px solid #2b3d5c !important;
        border-radius: 11px !important;
    }
    div[data-baseweb="select"] > div:focus-within,
    div[data-baseweb="input"] > div:focus-within {
        border-color: #3b82f6 !important;
        box-shadow: 0 0 0 3px #3b82f622 !important;
    }

    /* ---------- BUTTONS ---------- */
    .stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
        border-radius: 12px;
        border: 1px solid #3b82f655;
        background: linear-gradient(135deg, #2563eb, #7c3aed);
        color: #fff; font-weight: 700; min-height: 44px;
        transition: all .18s ease;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover, .stDownloadButton > button:hover {
        border-color: #93c5fd;
        box-shadow: 0 10px 28px rgba(59,130,246,.35);
        transform: translateY(-1px);
        color: #fff;
    }

    /* ---------- TABS ---------- */
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background: #101a2e; border-radius: 10px; padding: 8px 18px;
        border: 1px solid #24344f; color: #9fb3d1;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg,#2563eb,#7c3aed);
        color: #fff !important; border-color: transparent;
    }

    /* ---------- SIDEBAR ---------- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #070f1e, #0b1526);
        border-right: 1px solid #1c2b45;
    }
    section[data-testid="stSidebar"] .stButton > button {
        background: transparent; border: 1px solid #24344f;
        justify-content: flex-start; font-weight: 600;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        background: #16233c; border-color: #3b82f688;
        transform: none; box-shadow: none;
    }

    /* ---------- PREDICTION CARD ---------- */
    .pred-card {
        background: linear-gradient(135deg, #172554, #312e81 70%, #4c1d95);
        border: 1px solid #6366f1aa;
        border-radius: 22px;
        padding: 34px 28px;
        text-align: center;
        margin: 22px 0;
        box-shadow: 0 20px 55px rgba(49,46,129,.45);
        position: relative;
        overflow: hidden;
    }
    .pred-card::before {
        content:""; position:absolute; inset:0;
        background: radial-gradient(600px 200px at 50% -20%, #ffffff1f, transparent 70%);
    }
    .pred-label { color:#c7d2fe; font-size:15px; font-weight:600; letter-spacing:.5px; text-transform:uppercase; }
    .pred-price { color:#fff; font-size: 46px; font-weight: 850; margin: 10px 0 4px; letter-spacing:-1.5px; }
    .pred-range { color:#a5b4fc; font-size: 15px; font-weight: 600; }

    /* ---------- WELCOME ---------- */
    .welcome {
        background: linear-gradient(120deg, #064e3b, #047857);
        border: 1px solid #10b98188;
        border-radius: 18px;
        padding: 18px 24px;
        color: #fff;
        box-shadow: 0 14px 34px rgba(4,120,87,.28);
        margin-bottom: 20px;
    }

    /* ---------- FOOTER ---------- */
    .custom-footer {
        position: fixed; left:0; right:0; bottom:0; height: 56px;
        background: rgba(6,13,26,.97);
        border-top: 1px solid #1c2b45;
        display:flex; align-items:center; justify-content:center;
        z-index: 99999; backdrop-filter: blur(10px);
    }
    .footer-content { color:#7c8fab; font-size: 13px; text-align:center; }

    /* ---------- MISC ---------- */
    .divider { height:1px; background: linear-gradient(90deg, transparent, #24344f, transparent); margin: 26px 0; }

    ::-webkit-scrollbar { width: 9px; height: 9px; }
    ::-webkit-scrollbar-track { background: #0b1526; }
    ::-webkit-scrollbar-thumb { background:#24344f; border-radius: 6px; }
    ::-webkit-scrollbar-thumb:hover { background:#3b82f6; }

    @media (max-width: 768px) {
        .hero-title { font-size: 28px; }
        .pred-price { font-size: 32px; }
        .section-title { font-size: 20px; }
        .custom-footer { height: 60px; }
        .footer-content { font-size: 11px; }
    }
    </style>
    """, unsafe_allow_html=True)


# ============================================================
#  7. SESSION STATE
# ============================================================

def init_session() -> None:
    defaults = {
        "authenticated": False,
        "user_name": "",
        "user_email": "",
        "page": "Dashboard",
        "last_prediction": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ============================================================
#  8. AUTHENTICATION UI
# ============================================================

def render_auth_screen() -> None:
    st.markdown(f"""
    <div class="hero">
        <div class="hero-title">{APP_NAME}</div>
    </div>
    """, unsafe_allow_html=True)

    col_left, col_mid, col_right = st.columns([1, 1.6, 1])

    with col_mid:
        st.info("🔐 Please login or create an account to access the prediction engine.")

        login_tab, register_tab = st.tabs(["🔑 Login", "📝 Register"])

        with login_tab:
            st.markdown('<div class="section-title">Welcome back 👋</div>', unsafe_allow_html=True)

            email = st.text_input("Email Address", key="login_email",
                                  placeholder="you@example.com")
            password = st.text_input("Password", type="password", key="login_password",
                                     placeholder="••••••••")

            if st.button("🔐 Login", use_container_width=True, key="btn_login"):
                if not email or not password:
                    st.error("Please enter both email and password.")
                elif not is_valid_email(email):
                    st.error("Please enter a valid email address.")
                else:
                    ok, name, user_email = db.authenticate(email, password)
                    if ok:
                        st.session_state.authenticated = True
                        st.session_state.user_name = name
                        st.session_state.user_email = user_email
                        st.session_state.page = "Dashboard"
                        st.success(f"Welcome back, {name}!")
                        safe_rerun()
                    else:
                        st.error("❌ Invalid email or password.")

        with register_tab:
            st.markdown('<div class="section-title">Create your account 📝</div>', unsafe_allow_html=True)

            r_name = st.text_input("Full Name", key="reg_name", placeholder="Your full name")
            r_email = st.text_input("Email Address", key="reg_email", placeholder="you@example.com")
            r_pass = st.text_input("Password", type="password", key="reg_pass")
            r_conf = st.text_input("Confirm Password", type="password", key="reg_conf")

            if r_pass:
                score, label = password_strength(r_pass)
                colours = ["#ef4444", "#f97316", "#eab308", "#22c55e", "#10b981"]
                st.markdown(
                    f'<div style="margin-top:-6px;margin-bottom:10px;">'
                    f'<div style="height:6px;border-radius:99px;background:#1e293b;overflow:hidden;">'
                    f'<div style="width:{(score/4)*100}%;height:100%;background:{colours[score]};'
                    f'transition:width .3s ease;"></div></div>'
                    f'<span style="font-size:12px;color:{colours[score]};font-weight:700;">'
                    f'Strength: {label}</span></div>',
                    unsafe_allow_html=True,
                )

            if st.button("📝 Create Account", use_container_width=True, key="btn_register"):
                if not r_name or not r_email or not r_pass or not r_conf:
                    st.error("Please fill in all the fields.")
                elif len(r_name.strip()) < 2:
                    st.error("Please enter your full name.")
                elif not is_valid_email(r_email):
                    st.error("Please enter a valid email address.")
                elif len(r_pass) < 8:
                    st.error("Password must be at least 8 characters long.")
                elif password_strength(r_pass)[0] < 2:
                    st.error("Password is too weak. Add uppercase, numbers or symbols.")
                elif r_pass != r_conf:
                    st.error("Passwords do not match.")
                else:
                    ok, msg = db.create_user(r_name, r_email, r_pass)
                    if ok:
                        st.success(f"✅ {msg} You can now log in.")
                    else:
                        st.error(f"⚠️ {msg}")

    st.stop()


# ============================================================
#  9. PAGE — DASHBOARD
# ============================================================

def page_dashboard(df: pd.DataFrame, bundle: ModelBundle) -> None:
    st.markdown('<div class="section-title">📊 Platform Overview</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Live statistics from the training dataset and model registry.</div>',
        unsafe_allow_html=True,
    )

    m = bundle.metrics
    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("🚘 Listings", f"{len(df):,}")
    c2.metric("🏢 Brands", f"{df['company'].nunique()}")
    c3.metric("⛽ Fuel Types", f"{df['fuel_type'].nunique()}")
    c4.metric("🎯 Model R²", f"{m['r2']:.3f}")
    c5.metric("📉 MAE", format_inr(m["mae"]))

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    left, right = st.columns([1.15, 1])

    with left:
        st.markdown('<div class="section-title">💰 Price Distribution</div>', unsafe_allow_html=True)
        fig = px.histogram(
            df, x="price", nbins=45,
            color_discrete_sequence=["#3b82f6"],
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#cbd5e1", height=320,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis_title="Price (₹)", yaxis_title="Listings",
            bargap=0.06,
        )
        fig.update_xaxes(gridcolor="#1e293b")
        fig.update_yaxes(gridcolor="#1e293b")
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown('<div class="section-title">🏆 Top Brands by Avg. Price</div>', unsafe_allow_html=True)
        top = (
            df.groupby("company")["price"].mean()
            .sort_values(ascending=False).head(8).reset_index()
        )
        fig = px.bar(
            top, x="price", y="company", orientation="h",
            color="price", color_continuous_scale=["#1e3a8a", "#3b82f6", "#a78bfa"],
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#cbd5e1", height=320, coloraxis_showscale=False,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis_title="", yaxis_title="",
        )
        fig.update_xaxes(gridcolor="#1e293b")
        fig.update_yaxes(gridcolor="#1e293b", autorange="reversed")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-title">🤖 Model Leaderboard</div>', unsafe_allow_html=True)
    st.dataframe(
        bundle.leaderboard,
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        f"Winner: **{bundle.best_name}** · trained {bundle.trained_at} · "
        f"MAPE ≈ {bundle.metrics['mape']:.1f}%"
    )


# ============================================================
#  10. PAGE — PREDICT
# ============================================================

def page_predict(df: pd.DataFrame, bundle: ModelBundle) -> None:
    st.markdown('<div class="section-title">🔮 Car Price Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Fill in the vehicle details — the engine returns an estimate with a confidence band.</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)

    with left:
        company = st.selectbox("🏢 Company", sorted(df["company"].dropna().unique()))

        company_models = sorted(
            df.loc[df["company"] == company, "name"].dropna().unique()
        )
        model_name = st.selectbox("🚗 Car Model", company_models)

        year = st.number_input(
            "📅 Purchase Year",
            min_value=int(df["year"].min()),
            max_value=CURRENT_YEAR,
            value=int(df["year"].max()),
            step=1,
        )

    with right:
        fuel_type = st.selectbox("⛽ Fuel Type", sorted(df["fuel_type"].dropna().unique()))
        kms_driven = st.number_input(
            "🛣️ Kilometres Driven",
            min_value=0.0, max_value=float(MAX_KMS),
            value=30_000.0, step=1_000.0,
        )

        car_age = max(CURRENT_YEAR - int(year), 0)
        st.markdown(
            f'<div class="glass" style="padding:14px 18px;">'
            f'<span style="color:#8ba0bf;font-size:13px;">Estimated vehicle age</span><br>'
            f'<span style="color:#60a5fa;font-size:22px;font-weight:800;">{car_age} years</span>'
            f'<span style="color:#475569;margin:0 10px;">•</span>'
            f'<span style="color:#8ba0bf;font-size:13px;">Usage</span> '
            f'<span style="color:#c4b5fd;font-weight:700;">'
            f'{kms_driven / max(car_age, 1):,.0f} km/yr</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.write("")

    if st.button("🔮 Predict Car Price", use_container_width=True, key="btn_predict"):
        with st.spinner("Running the ensemble model..."):
            raw = pd.DataFrame([{
                "name": model_name,
                "company": company,
                "year": int(year),
                "kms_driven": float(kms_driven),
                "fuel_type": fuel_type,
            }])
            features = engineer_features(raw)

            for col in FEATURE_COLUMNS:
                if col not in features.columns:
                    features[col] = 0

            prediction = float(bundle.pipeline.predict(features[FEATURE_COLUMNS])[0])
            prediction = max(prediction, 0.0)

            band = 1.28 * bundle.residual_std
            low, high = max(0.0, prediction - band), prediction + band

        st.markdown(f"""
        <div class="pred-card">
            <div class="pred-label">🎯 Estimated Resale Value</div>
            <div class="pred-price">{format_inr(prediction)}</div>
            <div class="pred-range">Likely range: {format_inr(low)} — {format_inr(high)}</div>
            <div style="color:#94a3b8;font-size:13px;margin-top:10px;">
                Model: {bundle.best_name} · R² {bundle.metrics['r2']:.3f}
            </div>
        </div>
        """, unsafe_allow_html=True)

        db.save_prediction({
            "user_email": st.session_state.user_email,
            "company": company,
            "model_name": model_name,
            "year": int(year),
            "kms_driven": float(kms_driven),
            "fuel_type": fuel_type,
            "predicted_price": prediction,
            "price_low": low,
            "price_high": high,
        })

        st.session_state.last_prediction = {
            "company": company, "model_name": model_name, "year": int(year),
            "kms_driven": float(kms_driven), "fuel_type": fuel_type,
            "prediction": prediction, "low": low, "high": high,
        }

        st.success("✅ Prediction completed and saved to your history.")

        st.markdown('<div class="section-title">🔍 Comparable Listings</div>', unsafe_allow_html=True)
        similar = df[
            (df["company"] == company)
            & (df["fuel_type"] == fuel_type)
            & (df["year"].between(int(year) - 3, int(year) + 3))
        ].copy()

        if similar.empty:
            similar = df[df["company"] == company].copy()

        if not similar.empty:
            similar = similar.sort_values(
                "price", key=lambda s: (s - prediction).abs()
            ).head(6)
            similar["price"] = similar["price"].apply(format_inr)
            similar["kms_driven"] = similar["kms_driven"].apply(lambda v: f"{v:,.0f} km")
            st.dataframe(
                similar[["name", "year", "kms_driven", "fuel_type", "price"]]
                .rename(columns={
                    "name": "Model", "year": "Year", "kms_driven": "Driven",
                    "fuel_type": "Fuel", "price": "Listed Price",
                }),
                use_container_width=True, hide_index=True,
            )

    st.markdown(f"""
    <div class="glass" style="margin-top:26px;">
        <b style="color:#fff;">ℹ️ How the valuation works</b><br>
        <span style="color:#9fb3d1;font-size:14px;line-height:1.7;">
        The engine engineers <b>car age</b>, <b>annual usage intensity</b>,
        <b>brand tier</b> and <b>log-transformed mileage</b>, then applies a
        <b>{bundle.best_name}</b> ensemble trained on {bundle.metrics['train_rows']:,}
        listings and validated on {bundle.metrics['test_rows']:,} unseen records.
        Predictions are produced on a log-price scale and inverse-transformed,
        which keeps estimates stable across very expensive and budget vehicles.
        </span>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
#  11. PAGE — INSIGHTS
# ============================================================

def page_insights(df: pd.DataFrame, bundle: ModelBundle) -> None:
    st.markdown('<div class="section-title">📈 Market & Model Insights</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Understand what actually drives used-car prices.</div>',
        unsafe_allow_html=True,
    )

    tab_market, tab_model = st.tabs(["🏷️ Market Analytics", "🧠 Model Diagnostics"])

    with tab_market:
        c1, c2 = st.columns(2)

        with c1:
            fig = px.scatter(
                df.sample(min(len(df), 1500), random_state=RANDOM_STATE),
                x="year", y="price", color="fuel_type",
                color_discrete_sequence=["#3b82f6", "#a78bfa", "#34d399", "#f59e0b"],
                opacity=0.65,
            )
            fig.update_layout(
                title="Price vs Manufacturing Year",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#cbd5e1", height=380,
                margin=dict(l=10, r=10, t=50, b=10),
                legend_title="",
            )
            fig.update_xaxes(gridcolor="#1e293b")
            fig.update_yaxes(gridcolor="#1e293b")
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fuel_avg = df.groupby("fuel_type")["price"].mean().reset_index()
            fig = px.pie(
                fuel_avg, names="fuel_type", values="price", hole=0.55,
                color_discrete_sequence=["#3b82f6", "#7c3aed", "#10b981", "#f59e0b"],
            )
            fig.update_layout(
                title="Average Price by Fuel Type",
                paper_bgcolor="rgba(0,0,0,0)", font_color="#cbd5e1",
                height=380, margin=dict(l=10, r=10, t=50, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown('<div class="section-title">📉 Depreciation by Brand</div>', unsafe_allow_html=True)
        dep = (
            df.assign(age=CURRENT_YEAR - df["year"])
            .groupby("company")
            .agg(avg_price=("price", "mean"), avg_age=("age", "mean"), listings=("price", "size"))
            .query("listings >= 10")
            .sort_values("avg_price", ascending=False)
            .head(12)
            .reset_index()
        )
        st.dataframe(
            dep.rename(columns={
                "company": "Brand", "avg_price": "Avg Price (₹)",
                "avg_age": "Avg Age (yrs)", "listings": "Listings",
            }).style.format({
                "Avg Price (₹)": "{:,.0f}",
                "Avg Age (yrs)": "{:.1f}",
            }),
            use_container_width=True, hide_index=True,
        )

    with tab_model:
        c1, c2 = st.columns([1.1, 1])

        with c1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=bundle.test_actual, y=bundle.test_pred,
                mode="markers",
                marker=dict(size=7, color="#60a5fa", opacity=0.6,
                            line=dict(width=0)),
                name="Predictions",
            ))
            lim = [float(min(bundle.test_actual.min(), bundle.test_pred.min())),
                   float(max(bundle.test_actual.max(), bundle.test_pred.max()))]
            fig.add_trace(go.Scatter(
                x=lim, y=lim, mode="lines",
                line=dict(color="#f472b6", dash="dash", width=2),
                name="Perfect fit",
            ))
            fig.update_layout(
                title="Actual vs Predicted (Holdout Set)",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#cbd5e1", height=400,
                margin=dict(l=10, r=10, t=50, b=10),
                legend=dict(bgcolor="rgba(0,0,0,0)"),
            )
            fig.update_xaxes(gridcolor="#1e293b", title="Actual Price (₹)")
            fig.update_yaxes(gridcolor="#1e293b", title="Predicted Price (₹)")
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            st.markdown('<div class="section-title" style="margin-top:0;">🧩 Feature Importance</div>',
                        unsafe_allow_html=True)
            fi = bundle.feature_importance
            if fi.empty:
                st.info("Feature importance is not available for this estimator.")
            else:
                fi_top = fi.head(12).copy()
                fi_top["feature"] = (
                    fi_top["feature"]
                    .str.replace("cat__", "", regex=False)
                    .str.replace("num__", "", regex=False)
                )
                fig = px.bar(
                    fi_top.sort_values("importance"),
                    x="importance", y="feature", orientation="h",
                    color="importance",
                    color_continuous_scale=["#1e3a8a", "#3b82f6", "#a78bfa"],
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#cbd5e1", height=400, coloraxis_showscale=False,
                    margin=dict(l=10, r=10, t=10, b=10),
                    xaxis_title="Relative importance", yaxis_title="",
                )
                fig.update_xaxes(gridcolor="#1e293b")
                fig.update_yaxes(gridcolor="#1e293b")
                st.plotly_chart(fig, use_container_width=True)

        st.markdown('<div class="section-title">📋 Evaluation Metrics</div>', unsafe_allow_html=True)
        m = bundle.metrics
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("R² Score", f"{m['r2']:.4f}")
        k2.metric("MAE", format_inr(m["mae"]))
        k3.metric("RMSE", format_inr(m["rmse"]))
        k4.metric("MAPE", f"{m['mape']:.2f}%")

        st.dataframe(bundle.leaderboard, use_container_width=True, hide_index=True)


# ============================================================
#  12. PAGE — HISTORY
# ============================================================

def page_history() -> None:
    st.markdown('<div class="section-title">🕘 Prediction History</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Every valuation you run is stored against your account.</div>',
        unsafe_allow_html=True,
    )

    history = db.fetch_predictions(st.session_state.user_email, limit=200)

    if history.empty:
        st.info("No predictions yet. Head over to **Predict Price** to get started.")
        return

    view = history.copy()
    view["predicted_price"] = view["predicted_price"].apply(format_inr)
    view["price_low"] = view["price_low"].apply(format_inr)
    view["price_high"] = view["price_high"].apply(format_inr)
    view["kms_driven"] = view["kms_driven"].apply(lambda v: f"{v:,.0f}")

    st.dataframe(
        view.rename(columns={
            "created_at": "Date", "company": "Company", "model_name": "Model",
            "year": "Year", "kms_driven": "KM Driven", "fuel_type": "Fuel",
            "predicted_price": "Predicted", "price_low": "Low",
            "price_high": "High",
        }),
        use_container_width=True, hide_index=True,
    )

    c1, c2 = st.columns([1, 1])
    with c1:
        csv = history.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download History (CSV)",
            data=csv,
            file_name=f"car_price_history_{datetime.now():%Y%m%d}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with c2:
        if st.button("🗑️ Clear History", use_container_width=True):
            db.clear_predictions(st.session_state.user_email)
            st.success("History cleared.")
            safe_rerun()


# ============================================================
#  13. PAGE — SERVICES
# ============================================================

def page_services() -> None:
    st.markdown('<div class="section-title">🛠️ Our Services</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Everything the platform offers in one place.</div>',
        unsafe_allow_html=True,
    )

    cards = [
        ("🔮", "AI Price Prediction",
         "Instant resale valuation powered by a tuned ensemble model with a confidence band."),
        ("📊", "Data-Driven Valuation",
         "Company, model, year, fuel type, mileage and usage intensity all factor into the estimate."),
        ("🧠", "Multi-Model Benchmarking",
         "Random Forest, Gradient Boosting and Hist Gradient Boosting compete automatically."),
        ("📈", "Market Analytics",
         "Explore price distributions, brand depreciation and fuel-type trends visually."),
        ("🕘", "Prediction History",
         "Every valuation is logged to your account and exportable as CSV."),
        ("🔒", "Secure Accounts",
         "Hashed passwords, session management and per-user data isolation."),
    ]

    for row_start in range(0, len(cards), 3):
        cols = st.columns(3)
        for col, (icon, title, text) in zip(cols, cards[row_start:row_start + 3]):
            with col:
                st.markdown(f"""
                <div class="glass">
                    <div class="service-icon">{icon}</div>
                    <div class="service-title">{title}</div>
                    <div class="service-text">{text}</div>
                </div>
                """, unsafe_allow_html=True)
        st.write("")

    st.markdown("""
    <div class="glass" style="margin-top:12px;">
        <b style="color:#fff;">Why this platform?</b><br>
        <span style="color:#9fb3d1;font-size:14px;line-height:1.7;">
        A complete, end-to-end Machine Learning product — not a notebook demo.
        It covers data validation, feature engineering, model selection,
        explainability, persistence and a production-grade user interface.
        </span>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
#  14. PAGE — CONTACT
# ============================================================

def page_contact(bundle: ModelBundle) -> None:
    st.markdown('<div class="section-title">📞 Contact & Support</div>', unsafe_allow_html=True)

    left, right = st.columns([1.3, 1])

    with left:
        st.markdown("""
        <div class="glass" style="margin-bottom:18px;">
            <b style="color:#fff;">Have a question?</b><br>
            <span style="color:#9fb3d1;font-size:14px;">
            Send us a message — we usually respond within 24 hours.
            </span>
        </div>
        """, unsafe_allow_html=True)

        with st.form("contact_form", clear_on_submit=False):
            c_name = st.text_input("Your Name", value=st.session_state.user_name)
            c_email = st.text_input("Email", value=st.session_state.user_email)
            c_subject = st.text_input("Subject", placeholder="How can we help?")
            c_message = st.text_area("Message", height=150,
                                     placeholder="Describe your query in detail...")

            submitted = st.form_submit_button("📨 Send Message", use_container_width=True)

            if submitted:
                if not c_name or not c_email or not c_message:
                    st.error("Please complete all required fields.")
                elif not is_valid_email(c_email):
                    st.error("Please enter a valid email address.")
                else:
                    db.save_message(c_name, c_email, c_subject, c_message)
                    st.success("✅ Your message has been recorded. We'll be in touch soon!")

    with right:
        st.markdown(f"""
        <div class="glass">
            <b style="color:#fff;">📦 Project Information</b><br><br>
            <span style="color:#9fb3d1;font-size:14px;line-height:1.9;">
            🚗 <b style="color:#e2e8f0;">{APP_NAME}</b><br>
            🤖 Best model: <b style="color:#c4b5fd;">{bundle.best_name}</b><br>
            🎯 Holdout R²: <b style="color:#60a5fa;">{bundle.metrics['r2']:.4f}</b><br>
            📉 MAPE: <b style="color:#60a5fa;">{bundle.metrics['mape']:.2f}%</b><br>
            🕒 Trained: <b style="color:#e2e8f0;">{bundle.trained_at}</b><br>
            📈 Type: Regression / Supervised Learning
            </span>
        </div>
        """, unsafe_allow_html=True)


# ============================================================
#  15. SIDEBAR
# ============================================================

def render_sidebar(df: pd.DataFrame, bundle: ModelBundle) -> str:
    with st.sidebar:
        st.markdown(f"""
        <div style="padding: 6px 4px 16px 4px;">
            <div style="font-size:22px;font-weight:800;color:#fff;letter-spacing:-.6px;">
                {APP_NAME}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="glass" style="padding:16px;margin-bottom:18px;">
            <div style="font-size:12px;color:#8ba0bf;letter-spacing:.6px;">SIGNED IN AS</div>
            <div style="font-size:16px;font-weight:750;color:#fff;margin-top:4px;">
                {st.session_state.user_name}
            </div>
            <div style="font-size:12px;color:#7c8fab;">{st.session_state.user_email}</div>
        </div>
        """, unsafe_allow_html=True)

        pages = [
            "Dashboard",
            "Predict Price",
            "Market Insights",
            "History",
            "Services",
            "Contact",
        ]
        icons = {
            "Dashboard": "🏠", "Predict Price": "🔮", "Market Insights": "📈",
            "History": "🕘", "Services": "🛠️", "Contact": "📞",
        }

        current = st.session_state.page
        if current not in pages:
            current = "Dashboard"

        choice = st.radio(
            "Navigation",
            pages,
            index=pages.index(current),
            format_func=lambda p: f"{icons[p]}  {p}",
            label_visibility="collapsed",
        )

        if choice != st.session_state.page:
            st.session_state.page = choice
            safe_rerun()

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        st.markdown(f"""
        <div style="font-size:12px;color:#7c8fab;line-height:1.9;">
            <b style="color:#8ba0bf;">MODEL STATUS</b><br>
            Algorithm: <span style="color:#c4b5fd;">{bundle.best_name}</span><br>
            R²: <span style="color:#60a5fa;">{bundle.metrics['r2']:.3f}</span><br>
            Listings: <span style="color:#60a5fa;">{len(df):,}</span>
        </div>
        """, unsafe_allow_html=True)

        st.write("")
        if st.button("🚪 Logout", use_container_width=True):
            for key in ("authenticated", "user_name", "user_email", "last_prediction"):
                st.session_state[key] = False if key == "authenticated" else (
                    "" if key != "last_prediction" else None
                )
            st.session_state.page = "Dashboard"
            safe_rerun()

    return st.session_state.page


# ============================================================
#  16. FOOTER
# ============================================================

def render_footer() -> None:
    st.markdown(f"""
    <div class="custom-footer">
        <div class="footer-content">
            {APP_NAME} · Powered by Machine Learning
        </div>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
#  17. MAIN
# ============================================================

def main() -> None:
    st.set_page_config(
        page_title=APP_NAME,
        page_icon="",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_styles()
    init_session()
    db.init_schema()

    if not DATA_PATH.exists():
        st.error(
            f"❌ Dataset not found at `{DATA_PATH}`.\n\n"
            "Place `quikr_car_cleaned.csv` next to your app file, or set the "
            "`CAR_DATA_PATH` environment variable."
        )
        st.stop()

    if not st.session_state.authenticated:
        render_auth_screen()

    try:
        df = load_data(str(DATA_PATH))
    except Exception as exc:
        st.error(f"❌ Failed to load dataset: {exc}")
        st.stop()

    try:
        with st.spinner("🚀 Loading the prediction engine..."):
            bundle = get_model_bundle()
    except Exception as exc:
        logger.exception("Model training failed")
        st.error(f"❌ Model training failed: {exc}")
        st.stop()

    render_sidebar(df, bundle)

    st.markdown(f"""
    <div class="hero">
        <div class="hero-title">{APP_NAME}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="welcome">
        👋 <b>Welcome, {st.session_state.user_name}</b><br>
        <span style="opacity:.85;font-size:14px;">
            Your account is active. Explore the dashboard, run a valuation,
            or review your saved predictions.
        </span>
    </div>
    """, unsafe_allow_html=True)

    page = st.session_state.page

    if page == "Dashboard":
        page_dashboard(df, bundle)
    elif page == "Predict Price":
        page_predict(df, bundle)
    elif page == "Market Insights":
        page_insights(df, bundle)
    elif page == "History":
        page_history()
    elif page == "Services":
        page_services()
    elif page == "Contact":
        page_contact(bundle)
    else:
        page_dashboard(df, bundle)

    render_footer()


if __name__ == "__main__":
    main()
"""Komponen bersama, navbar animasi hover, CSS minimalis responsif, state, dan riwayat."""

from __future__ import annotations

from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import streamlit as st

from core.history_store import deserialize_dataset, save_history_entry
from core.holtwinters import (
    GridSearchResult,
    HoltWintersEvaluation,
    evaluate_model,
    forecast_m,
    format_id_number,
    grid_search_vectorized,
)

SAMPLE_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "gorontalo_berangkat.csv"
SAMPLE_SOURCE_NOTE = (
    "Jumlah penumpang BERANGKAT di bandara Provinsi Gorontalo, Jan 2015 – Des 2019 (60 bulan), "
    "BPS / Portal Data Indonesia."
)

BULAN_SHORT = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

MENU_ITEMS = [
    "Dashboard",
    "Data",
    "Prediksi",
    "Perhitungan",
    "Evaluasi",
    "Riwayat",
    "Unduh",
]


def inject_custom_css() -> None:
    """Terapkan gaya minimalis nuansa pink lembut, navbar pil animasi hover, dan ramah mobile."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

        html, body, [class*="css"], .stApp {
            font-family: 'Poppins', 'Segoe UI', Arial, sans-serif !important;
            background-color: #FAF7F8 !important;
            color: #1F2937 !important;
        }
        .stApp > header {
            background-color: transparent !important;
        }
        /* Sembunyikan sidebar karena seluruh navigasi ada di navbar atas */
        section[data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"],
        button[kind="header"] {
            display: none !important;
        }
        .main .block-container {
            padding-top: 0.85rem;
            padding-bottom: 2.2rem;
            max-width: 1280px;
        }

        /* Kartu putih minimalis (hanya untuk white_card()) */
        div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] .hw-card-anchor) {
            background-color: #FFFFFF !important;
            border-radius: 16px !important;
            border: 1px solid #F1E6EC !important;
            box-shadow: 0 2px 12px rgba(219, 39, 119, 0.04) !important;
            padding: 1rem 1.25rem !important;
        }
        .hw-card-anchor {
            display: none;
        }

        /* Brand Header Minimalis */
        .hw-topbar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.65rem;
            padding: 0.25rem 0.1rem 0.55rem 0.1rem;
        }
        .hw-brand {
            display: flex;
            align-items: center;
            gap: 0.65rem;
        }
        .hw-logo-badge {
            width: 30px;
            height: 30px;
            border-radius: 9px;
            background: linear-gradient(135deg, #EC4899 0%, #DB2777 100%);
            box-shadow: 0 3px 10px rgba(219, 39, 119, 0.25);
            display: inline-flex;
            align-items: center;
            justify-content: center;
            color: #FFFFFF;
            font-size: 0.78rem;
            font-weight: 700;
            flex-shrink: 0;
        }
        .hw-logo-text {
            font-size: 1.15rem;
            font-weight: 700;
            color: #1F2937;
            letter-spacing: -0.01em;
            line-height: 1.15;
        }
        .hw-logo-sub {
            font-size: 0.75rem;
            color: #6B7280;
        }
        .hw-top-pill {
            background-color: #FCE7F3;
            color: #9D174D;
            border: 1px solid #FBCFE8;
            border-radius: 999px;
            padding: 0.26rem 0.78rem;
            font-size: 0.75rem;
            font-weight: 600;
        }

        /* Navbar Pil Minimalis + Efek Hover Bergerak Tipis */
        [data-testid="stElementContainer"]:has(.hw-nav-anchor) {
            margin-bottom: 0 !important;
            height: 0 !important;
            overflow: hidden;
        }
        [data-testid="stElementContainer"]:has(.hw-nav-anchor) + [data-testid="stElementContainer"] div[data-testid="stRadio"] > div[role="radiogroup"] {
            display: flex !important;
            flex-direction: row !important;
            flex-wrap: wrap !important;
            align-items: center !important;
            gap: 0.35rem !important;
            background-color: #FFFFFF !important;
            border: 1px solid #EFE4EA !important;
            border-radius: 999px !important;
            padding: 0.35rem 0.45rem !important;
            box-shadow: 0 2px 12px rgba(31, 41, 55, 0.04) !important;
        }
        [data-testid="stElementContainer"]:has(.hw-nav-anchor) + [data-testid="stElementContainer"] label[data-baseweb="radio"] {
            background-color: transparent !important;
            border-radius: 999px !important;
            padding: 0.42rem 0.95rem !important;
            margin: 0 !important;
            cursor: pointer !important;
            border: 1px solid transparent !important;
            transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1),
                        background-color 0.2s ease,
                        color 0.2s ease,
                        box-shadow 0.2s ease !important;
        }
        [data-testid="stElementContainer"]:has(.hw-nav-anchor) + [data-testid="stElementContainer"] label[data-baseweb="radio"] > div:first-child {
            display: none !important;
        }
        [data-testid="stElementContainer"]:has(.hw-nav-anchor) + [data-testid="stElementContainer"] label[data-baseweb="radio"] p {
            color: #4B5563 !important;
            font-weight: 500 !important;
            font-size: 0.85rem !important;
            white-space: nowrap !important;
            margin: 0 !important;
            transition: color 0.2s ease !important;
        }
        [data-testid="stElementContainer"]:has(.hw-nav-anchor) + [data-testid="stElementContainer"] label[data-baseweb="radio"]:hover {
            transform: translateY(-2px) !important;
            background-color: #FDF2F8 !important;
            border-color: #FBCFE8 !important;
        }
        [data-testid="stElementContainer"]:has(.hw-nav-anchor) + [data-testid="stElementContainer"] label[data-baseweb="radio"]:hover p {
            color: #BE185D !important;
        }
        [data-testid="stElementContainer"]:has(.hw-nav-anchor) + [data-testid="stElementContainer"] label[data-baseweb="radio"]:has(input:checked) {
            background: linear-gradient(135deg, #DB2777 0%, #EC4899 100%) !important;
            border-color: transparent !important;
            box-shadow: 0 4px 12px rgba(219, 39, 119, 0.24) !important;
        }
        [data-testid="stElementContainer"]:has(.hw-nav-anchor) + [data-testid="stElementContainer"] label[data-baseweb="radio"]:has(input:checked):hover {
            transform: translateY(-2px) !important;
        }
        [data-testid="stElementContainer"]:has(.hw-nav-anchor) + [data-testid="stElementContainer"] label[data-baseweb="radio"]:has(input:checked) p {
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }

        /* Tombol aksi kontras tinggi + hover halus */
        .main div.stButton > button,
        .main div.stDownloadButton > button {
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-size: 0.85rem !important;
            min-height: 40px !important;
            transition: transform 0.18s ease, background-color 0.18s ease, box-shadow 0.18s ease !important;
        }
        .main div.stButton > button:hover,
        .main div.stDownloadButton > button:hover {
            transform: translateY(-1px) !important;
        }
        .main div.stButton > button[kind="primary"],
        .main div.stDownloadButton > button {
            background-color: #DB2777 !important;
            color: #FFFFFF !important;
            border: 1.5px solid #DB2777 !important;
            box-shadow: 0 2px 8px rgba(219, 39, 119, 0.20) !important;
        }
        .main div.stButton > button[kind="primary"]:hover,
        .main div.stDownloadButton > button:hover {
            background-color: #BE185D !important;
            border-color: #BE185D !important;
        }
        .main div.stButton > button[kind="secondary"] {
            background-color: #FFFFFF !important;
            color: #374151 !important;
            border: 1.5px solid #E5D7DF !important;
        }
        .main div.stButton > button[kind="secondary"]:hover {
            background-color: #FDF2F8 !important;
            color: #BE185D !important;
            border-color: #F472B6 !important;
        }

        /* Header halaman minimalis */
        .hw-page-header {
            padding: 0.35rem 0.15rem 0.65rem 0.15rem;
            margin-bottom: 0.35rem;
            border-bottom: 1px solid #EFE4EA;
        }
        .hw-page-title {
            font-size: 1.32rem;
            font-weight: 700;
            color: #1F2937;
            margin: 0;
            line-height: 1.25;
        }
        .hw-page-sub {
            font-size: 0.82rem;
            color: #6B7280;
            margin-top: 0.18rem;
        }

        /* Kartu KPI minimalis */
        .hw-kpi-card {
            background-color: #FFFFFF;
            border-radius: 16px;
            border: 1px solid #F1E6EC;
            box-shadow: 0 2px 10px rgba(219, 39, 119, 0.04);
            padding: 0.95rem 1.15rem;
            margin-bottom: 0.65rem;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .hw-kpi-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 16px rgba(219, 39, 119, 0.08);
        }
        .hw-kpi-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.28rem;
        }
        .hw-kpi-label {
            font-size: 0.71rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: #6B7280;
        }
        .hw-kpi-dot {
            width: 24px;
            height: 24px;
            border-radius: 50%;
            background-color: #FCE7F3;
            border: 1px solid #FBCFE8;
            display: inline-block;
            flex-shrink: 0;
        }
        .hw-kpi-value {
            font-size: 28px;
            font-weight: 700;
            color: #1F2937;
            line-height: 1.15;
            margin-bottom: 0.25rem;
        }
        .hw-kpi-unit {
            font-size: 0.88rem;
            font-weight: 500;
            color: #6B7280;
        }
        .hw-kpi-sub {
            font-size: 0.77rem;
            color: #6B7280;
        }
        .hw-text-pink { color: #BE185D; font-weight: 600; }
        .hw-text-green { color: #15803D; font-weight: 600; }
        .hw-text-amber { color: #B45309; font-weight: 600; }
        .hw-text-red { color: #DC2626; font-weight: 600; }

        /* Callout box */
        .hw-callout {
            background-color: #FDF2F8;
            border: 1px solid #FBCFE8;
            border-left: 3.5px solid #DB2777;
            border-radius: 10px;
            padding: 0.75rem 0.95rem;
            font-size: 0.82rem;
            color: #374151;
            line-height: 1.5;
            margin-top: 0.55rem;
        }

        /* Chip pink & abu */
        .hw-chip {
            display: inline-block;
            background-color: #FCE7F3;
            color: #9D174D;
            border: 1px solid #FBCFE8;
            border-radius: 999px;
            padding: 0.22rem 0.65rem;
            font-size: 0.76rem;
            font-weight: 600;
            margin: 0.15rem 0.2rem 0.15rem 0;
        }
        .hw-chip-grey {
            display: inline-block;
            background-color: #F3F4F6;
            color: #374151;
            border-radius: 999px;
            padding: 0.2rem 0.6rem;
            font-size: 0.74rem;
            font-weight: 600;
        }

        /* Baris key-value */
        .hw-kv-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.48rem 0;
            border-bottom: 1px solid #F3ECEF;
            font-size: 0.86rem;
        }
        .hw-kv-key { color: #6B7280; }
        .hw-kv-val { color: #1F2937; font-weight: 600; }

        /* Footer minimalis */
        .hw-footer {
            margin-top: 1.8rem;
            padding-top: 0.8rem;
            border-top: 1px solid #EFE4EA;
            color: #6B7280;
            font-size: 0.76rem;
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.4rem;
        }

        /* Responsif Mobile (HP) */
        @media (max-width: 768px) {
            .main .block-container {
                padding-left: 0.8rem !important;
                padding-right: 0.8rem !important;
                padding-top: 0.6rem !important;
            }
            .hw-topbar {
                padding: 0.15rem 0 0.45rem 0;
            }
            .hw-top-pill {
                display: none;
            }
            [data-testid="stElementContainer"]:has(.hw-nav-anchor) + [data-testid="stElementContainer"] div[data-testid="stRadio"] > div[role="radiogroup"] {
                flex-wrap: nowrap !important;
                overflow-x: auto !important;
                -webkit-overflow-scrolling: touch !important;
                scrollbar-width: none !important;
                border-radius: 14px !important;
                padding: 0.35rem !important;
            }
            [data-testid="stElementContainer"]:has(.hw-nav-anchor) + [data-testid="stElementContainer"] div[data-testid="stRadio"] > div[role="radiogroup"]::-webkit-scrollbar {
                display: none !important;
            }
            [data-testid="stElementContainer"]:has(.hw-nav-anchor) + [data-testid="stElementContainer"] label[data-baseweb="radio"] {
                padding: 0.45rem 0.85rem !important;
                flex-shrink: 0 !important;
            }
            .hw-page-title { font-size: 1.15rem; }
            .hw-kpi-value { font-size: 24px; }
            .main div.stButton > button,
            .main div.stDownloadButton > button {
                min-height: 44px !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@contextmanager
def white_card() -> Iterator[None]:
    """Buka st.container(border=True) bergaya kartu putih minimalis."""
    with st.container(border=True):
        st.markdown('<span class="hw-card-anchor"></span>', unsafe_allow_html=True)
        yield


def render_top_navbar() -> str:
    """Render header minimalis Holt-Winters dan navbar pil horizontal yang responsif."""
    st.markdown(
        """
        <div class="hw-topbar">
            <div class="hw-brand">
                <span class="hw-logo-badge">HW</span>
                <div>
                    <div class="hw-logo-text">Holt-Winters</div>
                    <div class="hw-logo-sub">Peramalan Deret Waktu Bulanan</div>
                </div>
            </div>
            <span class="hw-top-pill">Triple Exponential Smoothing</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pending = st.session_state.pop("pending_page", None)
    if pending in MENU_ITEMS:
        st.session_state.active_page = pending

    st.markdown('<span class="hw-nav-anchor"></span>', unsafe_allow_html=True)
    page = st.radio(
        "Navigasi",
        MENU_ITEMS,
        horizontal=True,
        label_visibility="collapsed",
        key="active_page",
    )
    return str(page)


def render_header(title: str, subtitle: str) -> None:
    """Render judul halaman minimalis."""
    st.markdown(
        f"""
        <div class="hw-page-header">
            <div class="hw-page-title">{title}</div>
            <div class="hw-page-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value_main: str, unit: str = "", sub_html: str = "") -> None:
    """Render kartu KPI putih minimalis."""
    unit_span = f' <span class="hw-kpi-unit">{unit}</span>' if unit else ""
    st.markdown(
        f"""
        <div class="hw-kpi-card">
            <div class="hw-kpi-top">
                <span class="hw-kpi-label">{label}</span>
                <span class="hw-kpi-dot"></span>
            </div>
            <div class="hw-kpi-value">{value_main}{unit_span}</div>
            <div class="hw-kpi-sub">{sub_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Render footer netral tanpa identitas pribadi."""
    st.markdown(
        """
        <div class="hw-footer">
            <span><strong>Holt-Winters Forecasting</strong></span>
            <span>Sumber data contoh: Penumpang berangkat bandara Provinsi Gorontalo (Jan 2015 – Des 2019, BPS / Portal Data Indonesia)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_sample_gorontalo() -> pd.DataFrame:
    """Muat dataset contoh penumpang berangkat Bandara Gorontalo (60 bulan)."""
    df = pd.read_csv(SAMPLE_DATA_PATH)
    df["tanggal"] = pd.to_datetime(df["tanggal"])
    df["nilai"] = pd.to_numeric(df["penumpang"], errors="coerce")
    df["keterangan"] = "Penumpang berangkat"
    return df[["tanggal", "nilai", "keterangan"]].sort_values("tanggal").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def cached_grid_search(
    y_train_tuple: tuple[float, ...],
    y_test_tuple: tuple[float, ...],
    season_length: int,
    model_type: str,
    step: float,
) -> GridSearchResult:
    """Pembungkus grid search tervektorisasi dengan cache Streamlit."""
    y_tr = np.array(y_train_tuple, dtype=np.float64)
    y_te = np.array(y_test_tuple, dtype=np.float64) if len(y_test_tuple) > 0 else None
    return grid_search_vectorized(
        y_train=y_tr,
        y_test=y_te,
        season_length=season_length,
        model_type=model_type,  # type: ignore[arg-type]
        step=step,
        top_n=10,
    )


def init_session_state() -> None:
    """Inisialisasi st.session_state agar pilihan pengguna tersimpan antarhalaman."""
    if "df_data" not in st.session_state:
        st.session_state.df_data = load_sample_gorontalo()
        st.session_state.value_label = "Penumpang berangkat"
        st.session_state.unit_label = "orang"
        st.session_state.source_note = SAMPLE_SOURCE_NOTE
        st.session_state.dataset_name = "Gorontalo (60 bln)"
        st.session_state.is_sample_gorontalo = True

    defaults: dict[str, Any] = {
        "active_page": "Dashboard",
        "season_length": 12,
        "n_train": 48,
        "model_choice": "Aditif",
        "alpha_add": 0.72,
        "beta_add": 0.01,
        "gamma_add": 0.99,
        "alpha_mul": 0.66,
        "beta_mul": 0.01,
        "gamma_mul": 0.99,
        "gs_step": 0.01,
        "gs_result_add": None,
        "gs_result_mul": None,
        "horizon": 12,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_new_dataset(
    new_df: pd.DataFrame,
    value_label: str,
    unit_label: str,
    source_note: str,
    is_sample: bool = False,
    dataset_name: str | None = None,
) -> None:
    """Perbarui dataset aktif di session_state dan reset cache hasil lama."""
    df_clean = new_df.copy()
    df_clean["tanggal"] = pd.to_datetime(df_clean["tanggal"])
    df_clean["nilai"] = pd.to_numeric(df_clean["nilai"], errors="coerce")
    if "keterangan" not in df_clean.columns:
        df_clean["keterangan"] = value_label
    df_clean = df_clean.sort_values("tanggal").reset_index(drop=True)

    st.session_state.df_data = df_clean[["tanggal", "nilai", "keterangan"]]
    st.session_state.value_label = value_label.strip() or "Nilai"
    st.session_state.unit_label = unit_label.strip()
    st.session_state.source_note = source_note
    st.session_state.dataset_name = dataset_name or f"{st.session_state.value_label} ({len(df_clean)} bln)"
    st.session_state.is_sample_gorontalo = is_sample

    L = int(st.session_state.season_length)
    if is_sample:
        st.session_state.season_length = 12
        st.session_state.n_train = 48
        st.session_state.alpha_add = 0.72
        st.session_state.beta_add = 0.01
        st.session_state.gamma_add = 0.99
        st.session_state.alpha_mul = 0.66
        st.session_state.beta_mul = 0.01
        st.session_state.gamma_mul = 0.99
    elif len(df_clean) >= 2 * L + 1:
        st.session_state.n_train = max(2 * L, int(round(0.8 * len(df_clean))))
    else:
        st.session_state.n_train = len(df_clean)

    st.session_state.gs_result_add = None
    st.session_state.gs_result_mul = None


def get_standardized_df() -> pd.DataFrame:
    """Ambil DataFrame aktif dengan kolom ['tanggal', 'nilai', 'keterangan']."""
    df = st.session_state.df_data.copy()
    if "nilai" not in df.columns and "penumpang" in df.columns:
        df["nilai"] = df["penumpang"]
    if "keterangan" not in df.columns:
        df["keterangan"] = st.session_state.value_label
    out = pd.DataFrame(
        {
            "tanggal": pd.to_datetime(df["tanggal"], errors="coerce"),
            "nilai": pd.to_numeric(df["nilai"], errors="coerce"),
            "keterangan": df["keterangan"].astype(str),
        }
    )
    if out["tanggal"].notna().all():
        out = out.sort_values("tanggal")
    return out.reset_index(drop=True)


def validate_dataframe(df: pd.DataFrame, season_length: int) -> dict[str, Any]:
    """Validasi panjang minimal 2*L, urutan bulan berurutan, nilai kosong, dan nilai <= 0."""
    errors: list[str] = []
    warnings: list[str] = []

    if df is None or df.empty:
        return {"ok": False, "errors": ["Data masih kosong."], "warnings": [], "can_multiplicative": False}

    if df["tanggal"].isna().any():
        errors.append("Terdapat tanggal kosong atau format tanggal gagal dibaca.")
    if df["nilai"].isna().any():
        n_na = int(df["nilai"].isna().sum())
        errors.append(f"Terdapat {n_na} baris nilai kosong atau bukan angka.")

    if not errors:
        dates = pd.to_datetime(df["tanggal"])
        if dates.duplicated().any():
            errors.append("Terdapat bulan/tanggal duplikat pada data.")
        ym = dates.dt.year * 12 + dates.dt.month
        diffs = ym.diff().dropna()
        if len(diffs) > 0 and not (diffs == 1).all():
            bad_count = int((diffs != 1).sum())
            warnings.append(
                f"Terdeteksi {bad_count} celah antarbulan (selisih bukan 1 bulan). Pastikan data bulanan berurutan."
            )

    n_rows = len(df)
    if n_rows < 2 * season_length:
        errors.append(f"Jumlah data ({n_rows} bulan) kurang dari minimal 2 × L = {2 * season_length} bulan.")

    has_non_pos = bool((pd.to_numeric(df["nilai"], errors="coerce") <= 0).any())
    if has_non_pos:
        warnings.append(
            "Peringatan: terdapat nilai nol/negatif (≤ 0); tidak diperbolehkan untuk model Multiplikatif karena pembagian."
        )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "can_multiplicative": not has_non_pos,
    }


def get_active_model_type(can_multiplicative: bool) -> str:
    """Kembalikan 'additive' atau 'multiplicative' sesuai pilihan aktif."""
    if st.session_state.model_choice == "Multiplikatif" and can_multiplicative:
        return "multiplicative"
    return "additive"


def get_params(model_type: str) -> tuple[float, float, float]:
    """Ambil tuple (alpha, beta, gamma) sesuai model."""
    if model_type == "additive":
        return (
            float(st.session_state.alpha_add),
            float(st.session_state.beta_add),
            float(st.session_state.gamma_add),
        )
    return (
        float(st.session_state.alpha_mul),
        float(st.session_state.beta_mul),
        float(st.session_state.gamma_mul),
    )


def compute_evaluation(df: pd.DataFrame, model_type: str) -> HoltWintersEvaluation:
    """Hitung evaluasi data latih & uji untuk model terpilih."""
    L = int(st.session_state.season_length)
    n_train = min(max(2 * L, int(st.session_state.n_train)), len(df))
    st.session_state.n_train = n_train
    alpha, beta, gamma = get_params(model_type)
    return evaluate_model(
        y_all=df["nilai"].to_numpy(dtype=np.float64),
        n_train=n_train,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        season_length=L,
        model_type=model_type,  # type: ignore[arg-type]
    )


def build_future_forecast(df: pd.DataFrame, model_type: str, horizon: int) -> pd.DataFrame:
    """Latih ulang model memakai seluruh data lalu hitung ramalan m langkah ke depan."""
    L = int(st.session_state.season_length)
    y_all = df["nilai"].to_numpy(dtype=np.float64)
    alpha, beta, gamma = get_params(model_type)
    ev_full = evaluate_model(
        y_all=y_all,
        n_train=len(y_all),
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        season_length=L,
        model_type=model_type,  # type: ignore[arg-type]
    )
    res = ev_full.train_result
    fc = forecast_m(
        last_level=float(res.level[-1]),
        last_trend=float(res.trend[-1]),
        last_seasonals=res.seasonal[-L:],
        horizon=horizon,
        model_type=model_type,  # type: ignore[arg-type]
        season_length=L,
    )
    last_dt = pd.Timestamp(df["tanggal"].iloc[-1])
    future_dates = pd.date_range(start=last_dt + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    return pd.DataFrame(
        {
            "Tanggal": future_dates,
            "Bulan": [format_month_short(d) for d in future_dates],
            "Bulan_Pendek": [BULAN_SHORT[int(d.month) - 1] for d in future_dates],
            "Periode": np.arange(len(y_all) + 1, len(y_all) + horizon + 1),
            "m": np.arange(1, horizon + 1),
            "Ramalan": fc,
        }
    )


def record_history(df: pd.DataFrame, val_info: dict[str, Any], action_type: str) -> int | None:
    """Catat snapshot dataset, parameter, dan metrik saat ini ke SQLite riwayat."""
    if not val_info.get("ok"):
        return None
    mtype = get_active_model_type(val_info["can_multiplicative"])
    ev = compute_evaluation(df, mtype)
    horizon = int(st.session_state.horizon)
    fdf = build_future_forecast(df, mtype, horizon=max(1, horizon))
    next_fc = float(fdf["Ramalan"].iloc[0]) if not fdf.empty else None
    next_lbl = str(fdf["Bulan"].iloc[0]) if not fdf.empty else ""
    lewis = ev.test_metrics.lewis if ev.test_metrics else ev.train_metrics.lewis

    return save_history_entry(
        df=df,
        action_type=action_type,
        dataset_name=str(st.session_state.get("dataset_name", st.session_state.value_label)),
        value_label=str(st.session_state.value_label),
        unit_label=str(st.session_state.unit_label),
        model_type=mtype,
        alpha=ev.alpha,
        beta=ev.beta,
        gamma=ev.gamma,
        season_length=ev.season_length,
        n_train=ev.n_train,
        n_test=ev.n_test,
        horizon=horizon,
        mse_train=ev.train_metrics.mse,
        mape_train=ev.train_metrics.mape,
        mse_test=ev.test_metrics.mse if ev.test_metrics else None,
        mape_test=ev.test_metrics.mape if ev.test_metrics else None,
        next_forecast=next_fc,
        next_label=next_lbl,
        lewis=lewis,
    )


def restore_from_history(entry: dict[str, Any], target_page: str = "Prediksi") -> None:
    """Muat ulang dataset dan parameter dari satu entri riwayat ke session_state."""
    restored_df = deserialize_dataset(entry["dataset_json"])
    is_samp = "Gorontalo" in str(entry["dataset_name"]) and len(restored_df) == 60
    st.session_state.df_data = restored_df
    st.session_state.value_label = entry["value_label"]
    st.session_state.unit_label = entry["unit_label"]
    st.session_state.dataset_name = entry["dataset_name"]
    st.session_state.source_note = f"Dimuat ulang dari riwayat ({entry['created_at']})"
    st.session_state.is_sample_gorontalo = is_samp

    st.session_state.season_length = int(entry["season_length"])
    st.session_state.n_train = int(entry["n_train"])
    st.session_state.horizon = int(entry["horizon"])
    if entry["model_type"] == "multiplicative":
        st.session_state.model_choice = "Multiplikatif"
        st.session_state.alpha_mul = float(entry["alpha"])
        st.session_state.beta_mul = float(entry["beta"])
        st.session_state.gamma_mul = float(entry["gamma"])
    else:
        st.session_state.model_choice = "Aditif"
        st.session_state.alpha_add = float(entry["alpha"])
        st.session_state.beta_add = float(entry["beta"])
        st.session_state.gamma_add = float(entry["gamma"])

    st.session_state.gs_result_add = None
    st.session_state.gs_result_mul = None
    st.session_state.pop("data_table_editor", None)
    st.session_state.pending_page = target_page


def format_month_short(dt: pd.Timestamp) -> str:
    """Format tanggal menjadi 'Des 2019'."""
    if pd.isna(dt):
        return "-"
    return f"{BULAN_SHORT[int(dt.month) - 1]} {int(dt.year)}"


def format_month_full(dt: pd.Timestamp) -> str:
    """Format tanggal menjadi 'Januari 2020'."""
    bulan_full = [
        "Januari",
        "Februari",
        "Maret",
        "April",
        "Mei",
        "Juni",
        "Juli",
        "Agustus",
        "September",
        "Oktober",
        "November",
        "Desember",
    ]
    if pd.isna(dt):
        return "-"
    return f"{bulan_full[int(dt.month) - 1]} {int(dt.year)}"


def parse_uploaded_file(uploaded_file: Any) -> pd.DataFrame:
    """Baca file CSV atau Excel yang diunggah pengguna."""
    name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()
    if name.endswith(".csv"):
        text_head = raw_bytes[:2048].decode("utf-8", errors="ignore")
        sep = ";" if text_head.count(";") > text_head.count(",") else ","
        df = pd.read_csv(BytesIO(raw_bytes), sep=sep)
    elif name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(BytesIO(raw_bytes))
    else:
        raise ValueError("Format file harus .csv, .xlsx, atau .xls.")
    if df.empty or len(df.columns) < 2:
        raise ValueError("File harus berisi minimal 2 kolom (tanggal dan nilai).")
    return df


def auto_detect_columns(df: pd.DataFrame) -> tuple[str, str]:
    """Deteksi otomatis kolom tanggal dan kolom nilai numerik."""
    cols = list(df.columns)
    date_col = cols[0]
    for c in cols:
        cname = str(c).lower()
        if any(k in cname for k in ("tanggal", "date", "bulan", "periode", "waktu", "time")):
            date_col = c
            break
    else:
        for c in cols:
            if pd.to_datetime(df[c], errors="coerce").notna().mean() > 0.8:
                date_col = c
                break

    val_col = [c for c in cols if c != date_col][0]
    for c in cols:
        if c == date_col:
            continue
        if pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.8:
            val_col = c
            break
    return str(date_col), str(val_col)

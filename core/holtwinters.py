"""Modul inti peramalan deret waktu metode Holt-Winters (Triple Exponential Smoothing).

Seluruh rumus ditulis eksplisit dengan Python dan NumPy tanpa statsmodels agar
setiap langkah perhitungan dapat diaudit dan identik dengan perhitungan Excel.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, Literal

import numpy as np
import pandas as pd

ModelType = Literal["additive", "multiplicative"]

NAMA_BULAN_ID = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "Mei",
    "Jun",
    "Jul",
    "Agu",
    "Sep",
    "Okt",
    "Nov",
    "Des",
]


@dataclass
class HoltWintersInit:
    """Komponen inisialisasi Holt-Winters pada akhir musim pertama (t = L)."""

    a_init: float
    t_init: float
    s_init: np.ndarray
    diff: np.ndarray
    season_length: int
    model_type: ModelType


@dataclass
class HoltWintersResult:
    """Hasil pemulusan data latih Holt-Winters untuk periode t = 1..n_train."""

    model_type: ModelType
    alpha: float
    beta: float
    gamma: float
    season_length: int
    init: HoltWintersInit
    y_train: np.ndarray
    level: np.ndarray
    trend: np.ndarray
    seasonal: np.ndarray
    forecast: np.ndarray
    error: np.ndarray
    abs_error: np.ndarray
    sq_error: np.ndarray
    ape: np.ndarray


@dataclass
class ErrorMetrics:
    """Kumpulan metrik kesalahan peramalan dan kategori Lewis (1982)."""

    mse: float
    rmse: float
    mae: float
    mape: float
    lewis: str


@dataclass
class HoltWintersEvaluation:
    """Hasil lengkap evaluasi data latih dan data uji untuk satu model."""

    model_type: ModelType
    alpha: float
    beta: float
    gamma: float
    season_length: int
    n_train: int
    n_test: int
    train_result: HoltWintersResult
    test_forecast: np.ndarray
    test_error: np.ndarray
    test_abs_error: np.ndarray
    test_sq_error: np.ndarray
    test_ape: np.ndarray
    train_metrics: ErrorMetrics
    test_metrics: ErrorMetrics | None


@dataclass
class GridSearchResult:
    """Hasil pencarian parameter terbaik (grid search) berbasis MSE latih."""

    model_type: ModelType
    best_alpha: float
    best_beta: float
    best_gamma: float
    best_mse_train: float
    best_mape_train: float
    best_mse_test: float | None
    best_mape_test: float | None
    top_results: pd.DataFrame
    total_combinations: int
    elapsed_seconds: float
    step: float


def _validate_series(y: np.ndarray, season_length: int, model_type: str) -> np.ndarray:
    """Validasi array data deret waktu dan parameter dasar."""
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("Data deret waktu harus berupa vektor satu dimensi.")
    if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
        raise ValueError("Data mengandung nilai kosong (NaN) atau tak hingga.")
    if season_length < 2:
        raise ValueError("Panjang musim (L) minimal harus 2.")
    if len(arr) < 2 * season_length:
        raise ValueError(
            f"Jumlah data ({len(arr)}) terlalu pendek. Minimal dibutuhkan 2 x L = {2 * season_length} periode."
        )
    if model_type not in ("additive", "multiplicative"):
        raise ValueError("Jenis model harus 'additive' atau 'multiplicative'.")
    if model_type == "multiplicative" and np.any(arr <= 0):
        raise ValueError(
            "Model multiplikatif membutuhkan semua nilai data > 0 karena terdapat operasi pembagian."
        )
    return arr


def _validate_params(alpha: float, beta: float, gamma: float) -> None:
    """Validasi rentang parameter pemulusan alpha, beta, gamma."""
    for name, val in (("alpha", alpha), ("beta", beta), ("gamma", gamma)):
        if not (0.0 < float(val) < 1.0):
            raise ValueError(f"Parameter {name} harus berada di antara 0 dan 1 (eksklusif), diterima {val}.")


def init_components(
    y: np.ndarray | list[float],
    season_length: int = 12,
    model_type: ModelType = "additive",
) -> HoltWintersInit:
    """Hitung komponen inisialisasi A_L, T_L, dan S_1..S_L dari 2*L data pertama.

    Rumus:
        A_L = rata-rata(Y_1 .. Y_L)
        T_L = jumlah_{i=1..L} [Y_(L+i) - Y_i] / L^2
        Aditif:        S_i = Y_i - A_L  (i = 1..L)
        Multiplikatif: S_i = Y_i / A_L  (i = 1..L)
    """
    arr = _validate_series(np.asarray(y, dtype=np.float64), season_length, model_type)
    L = int(season_length)

    a_init = float(np.mean(arr[:L]))
    diff = arr[L : 2 * L] - arr[:L]
    t_init = float(np.sum(diff) / (L * L))

    if model_type == "additive":
        s_init = arr[:L] - a_init
    else:
        if a_init == 0.0:
            raise ValueError("Rata-rata musim pertama (A_L) bernilai 0 sehingga tidak bisa dipakai pada model multiplikatif.")
        s_init = arr[:L] / a_init

    return HoltWintersInit(
        a_init=a_init,
        t_init=t_init,
        s_init=s_init.astype(np.float64),
        diff=diff.astype(np.float64),
        season_length=L,
        model_type=model_type,
    )


def _run_holt_winters(
    y_train: np.ndarray | list[float],
    alpha: float,
    beta: float,
    gamma: float,
    season_length: int,
    model_type: ModelType,
) -> HoltWintersResult:
    """Jalankan iterasi pemulusan Holt-Winters untuk periode t = L+1..n_train."""
    _validate_params(alpha, beta, gamma)
    arr = _validate_series(np.asarray(y_train, dtype=np.float64), season_length, model_type)
    L = int(season_length)
    n = len(arr)

    init = init_components(arr, season_length=L, model_type=model_type)

    level = np.full(n, np.nan, dtype=np.float64)
    trend = np.full(n, np.nan, dtype=np.float64)
    seasonal = np.full(n, np.nan, dtype=np.float64)
    forecast = np.full(n, np.nan, dtype=np.float64)
    error = np.full(n, np.nan, dtype=np.float64)
    abs_error = np.full(n, np.nan, dtype=np.float64)
    sq_error = np.full(n, np.nan, dtype=np.float64)
    ape = np.full(n, np.nan, dtype=np.float64)

    level[L - 1] = init.a_init
    trend[L - 1] = init.t_init
    seasonal[:L] = init.s_init

    a = float(alpha)
    b = float(beta)
    g = float(gamma)

    for t in range(L, n):
        a_prev = level[t - 1]
        t_prev = trend[t - 1]
        s_prev = seasonal[t - L]
        y_t = arr[t]

        if model_type == "additive":
            f_t = a_prev + t_prev + s_prev
            a_t = a * (y_t - s_prev) + (1.0 - a) * (a_prev + t_prev)
            tr_t = b * (a_t - a_prev) + (1.0 - b) * t_prev
            s_t = g * (y_t - a_t) + (1.0 - g) * s_prev
        else:
            if s_prev == 0.0:
                raise ValueError(f"Komponen musiman S_{t - L + 1} bernilai 0 pada pembagian multiplikatif.")
            f_t = (a_prev + t_prev) * s_prev
            a_t = a * (y_t / s_prev) + (1.0 - a) * (a_prev + t_prev)
            if a_t == 0.0:
                raise ValueError(f"Komponen level A_{t + 1} bernilai 0 pada pembagian multiplikatif.")
            tr_t = b * (a_t - a_prev) + (1.0 - b) * t_prev
            s_t = g * (y_t / a_t) + (1.0 - g) * s_prev

        e_t = y_t - f_t
        abs_e = abs(e_t)
        sq_e = e_t * e_t
        ape_t = abs(e_t / y_t) * 100.0 if y_t != 0.0 else np.nan

        level[t] = a_t
        trend[t] = tr_t
        seasonal[t] = s_t
        forecast[t] = f_t
        error[t] = e_t
        abs_error[t] = abs_e
        sq_error[t] = sq_e
        ape[t] = ape_t

    return HoltWintersResult(
        model_type=model_type,
        alpha=a,
        beta=b,
        gamma=g,
        season_length=L,
        init=init,
        y_train=arr,
        level=level,
        trend=trend,
        seasonal=seasonal,
        forecast=forecast,
        error=error,
        abs_error=abs_error,
        sq_error=sq_error,
        ape=ape,
    )


def run_additive(
    y_train: np.ndarray | list[float],
    alpha: float,
    beta: float,
    gamma: float,
    season_length: int = 12,
) -> HoltWintersResult:
    """Jalankan metode Holt-Winters Aditif pada data latih."""
    return _run_holt_winters(y_train, alpha, beta, gamma, season_length, "additive")


def run_multiplicative(
    y_train: np.ndarray | list[float],
    alpha: float,
    beta: float,
    gamma: float,
    season_length: int = 12,
) -> HoltWintersResult:
    """Jalankan metode Holt-Winters Multiplikatif pada data latih."""
    return _run_holt_winters(y_train, alpha, beta, gamma, season_length, "multiplicative")


def forecast_m(
    last_level: float,
    last_trend: float,
    last_seasonals: np.ndarray | list[float],
    horizon: int,
    model_type: ModelType = "additive",
    season_length: int = 12,
) -> np.ndarray:
    """Hitung ramalan m langkah ke depan (m = 1..horizon) dari A_n, T_n, dan L nilai S terakhir.

    Rumus:
        Aditif:        F_(n+m) = A_n + m * T_n + S_(n - L + ((m - 1) mod L) + 1)
        Multiplikatif: F_(n+m) = (A_n + m * T_n) * S_(n - L + ((m - 1) mod L) + 1)
    """
    if horizon < 1:
        return np.array([], dtype=np.float64)
    s_arr = np.asarray(last_seasonals, dtype=np.float64)
    L = int(season_length)
    if len(s_arr) != L:
        raise ValueError(f"Panjang vektor musiman terakhir ({len(s_arr)}) harus sama dengan L ({L}).")
    if model_type not in ("additive", "multiplicative"):
        raise ValueError("Jenis model harus 'additive' atau 'multiplicative'.")

    m_steps = np.arange(1, horizon + 1, dtype=np.float64)
    s_idx = (np.arange(horizon) % L)
    s_terms = s_arr[s_idx]
    base = float(last_level) + m_steps * float(last_trend)
    if model_type == "additive":
        return base + s_terms
    return base * s_terms


def lewis_criteria(mape: float) -> str:
    """Klasifikasikan akurasi MAPE berdasarkan kriteria Lewis (1982)."""
    if np.isnan(mape):
        return "Tidak terdefinisi (ada Y = 0)"
    if mape < 10.0:
        return "Sangat baik"
    if mape < 20.0:
        return "Baik"
    if mape < 50.0:
        return "Cukup"
    return "Buruk"


def metrics(y_true: np.ndarray | list[float], y_pred: np.ndarray | list[float]) -> ErrorMetrics:
    """Hitung MSE, RMSE, MAE, MAPE (%), serta kategori Lewis (1982)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if len(yt) != len(yp):
        raise ValueError("Panjang y_true dan y_pred harus sama.")
    if len(yt) == 0:
        raise ValueError("Data evaluasi tidak boleh kosong.")

    err = yt - yp
    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    if np.any(yt == 0):
        mape = float("nan")
    else:
        mape = float(np.mean(np.abs(err / yt)) * 100.0)
    return ErrorMetrics(
        mse=mse,
        rmse=rmse,
        mae=mae,
        mape=mape,
        lewis=lewis_criteria(mape),
    )


def naive_seasonal(
    y_all: np.ndarray | list[float],
    n_train: int,
    season_length: int = 12,
) -> np.ndarray:
    """Hitung ramalan pembanding Naif Musiman pada periode uji: F_t = Y_(t - L)."""
    arr = np.asarray(y_all, dtype=np.float64)
    L = int(season_length)
    if n_train < L:
        raise ValueError(f"n_train ({n_train}) minimal harus sebesar L ({L}) untuk Naif Musiman.")
    if n_train >= len(arr):
        return np.array([], dtype=np.float64)
    return arr[n_train - L : len(arr) - L].copy()


def evaluate_model(
    y_all: np.ndarray | list[float],
    n_train: int,
    alpha: float,
    beta: float,
    gamma: float,
    season_length: int = 12,
    model_type: ModelType = "additive",
) -> HoltWintersEvaluation:
    """Jalankan pelatihan Holt-Winters pada n_train data dan evaluasi pada sisa data uji."""
    arr = np.asarray(y_all, dtype=np.float64)
    L = int(season_length)
    if not (2 * L <= n_train <= len(arr)):
        raise ValueError(
            f"n_train ({n_train}) harus berada di antara 2*L ({2 * L}) dan jumlah data ({len(arr)})."
        )

    y_train = arr[:n_train]
    y_test = arr[n_train:]
    n_test = len(y_test)

    if model_type == "additive":
        res = run_additive(y_train, alpha, beta, gamma, season_length=L)
    else:
        res = run_multiplicative(y_train, alpha, beta, gamma, season_length=L)

    train_m = metrics(y_train[L:], res.forecast[L:])

    if n_test > 0:
        last_a = float(res.level[n_train - 1])
        last_t = float(res.trend[n_train - 1])
        last_s = res.seasonal[n_train - L : n_train]
        test_fc = forecast_m(last_a, last_t, last_s, n_test, model_type=model_type, season_length=L)
        test_err = y_test - test_fc
        test_abs = np.abs(test_err)
        test_sq = test_err ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            test_ape = np.where(y_test != 0.0, np.abs(test_err / y_test) * 100.0, np.nan)
        test_m = metrics(y_test, test_fc)
    else:
        test_fc = np.array([], dtype=np.float64)
        test_err = np.array([], dtype=np.float64)
        test_abs = np.array([], dtype=np.float64)
        test_sq = np.array([], dtype=np.float64)
        test_ape = np.array([], dtype=np.float64)
        test_m = None

    return HoltWintersEvaluation(
        model_type=model_type,
        alpha=float(alpha),
        beta=float(beta),
        gamma=float(gamma),
        season_length=L,
        n_train=n_train,
        n_test=n_test,
        train_result=res,
        test_forecast=test_fc,
        test_error=test_err,
        test_abs_error=test_abs,
        test_sq_error=test_sq,
        test_ape=test_ape,
        train_metrics=train_m,
        test_metrics=test_m,
    )


def build_calculation_table(
    dates: pd.Series | pd.DatetimeIndex | list,
    y_all: np.ndarray | list[float],
    evaluation: HoltWintersEvaluation,
) -> pd.DataFrame:
    """Bangun tabel perhitungan langkah demi langkah persis seperti kolom Excel (A..O)."""
    dt = pd.to_datetime(dates)
    arr = np.asarray(y_all, dtype=np.float64)
    n_total = len(arr)
    n_train = evaluation.n_train
    L = evaluation.season_length
    res = evaluation.train_result

    years: list[int | None] = []
    months: list[str] = []
    prev_year = None
    for d in dt:
        yr = int(d.year)
        years.append(yr if yr != prev_year else None)
        prev_year = yr
        months.append(NAMA_BULAN_ID[int(d.month) - 1])

    selisih = np.full(n_total, np.nan, dtype=np.float64)
    selisih[:L] = res.init.diff

    at_col = np.full(n_total, np.nan, dtype=np.float64)
    tt_col = np.full(n_total, np.nan, dtype=np.float64)
    st_col = np.full(n_total, np.nan, dtype=np.float64)
    fc_col = np.full(n_total, np.nan, dtype=np.float64)
    err_col = np.full(n_total, np.nan, dtype=np.float64)
    abs_col = np.full(n_total, np.nan, dtype=np.float64)
    sq_col = np.full(n_total, np.nan, dtype=np.float64)
    ape_col = np.full(n_total, np.nan, dtype=np.float64)
    m_col = np.full(n_total, np.nan, dtype=np.float64)

    at_col[:n_train] = res.level
    tt_col[:n_train] = res.trend
    st_col[:n_train] = res.seasonal
    fc_col[:n_train] = res.forecast
    err_col[:n_train] = res.error
    abs_col[:n_train] = res.abs_error
    sq_col[:n_train] = res.sq_error
    ape_col[:n_train] = res.ape

    if evaluation.n_test > 0:
        fc_col[n_train:] = evaluation.test_forecast
        err_col[n_train:] = evaluation.test_error
        abs_col[n_train:] = evaluation.test_abs_error
        sq_col[n_train:] = evaluation.test_sq_error
        ape_col[n_train:] = evaluation.test_ape
        m_col[n_train:] = np.arange(1, evaluation.n_test + 1, dtype=np.float64)

    ket = []
    for idx in range(n_total):
        if idx < L:
            ket.append("Inisialisasi (musim ke-1)")
        elif idx < n_train:
            ket.append("Pemulusan (data latih)")
        else:
            ket.append("Ramalan (data uji)")

    return pd.DataFrame(
        {
            "Tahun": years,
            "Tahun_Penuh": [int(d.year) for d in dt],
            "Bulan": months,
            "Y": arr,
            "Periode": np.arange(1, n_total + 1, dtype=int),
            "Selisih": selisih,
            "At": at_col,
            "Tt": tt_col,
            "St": st_col,
            "Forecast": fc_col,
            "Error": err_col,
            "ABS_Error": abs_col,
            "Error2": sq_col,
            "APE": ape_col,
            "m": m_col,
            "Keterangan": ket,
        }
    )


def format_csv_calculation_table(calc_df: pd.DataFrame) -> pd.DataFrame:
    """Siapkan DataFrame ekspor CSV agar judul kolom dan tipe integer (Tahun, m) selaras dengan Excel."""
    out = pd.DataFrame(
        {
            "Tahun": pd.Series(calc_df["Tahun_Penuh"], dtype="Int64"),
            "Bulan": calc_df["Bulan"],
            "Y": calc_df["Y"],
            "Periode": pd.Series(calc_df["Periode"], dtype="Int64"),
            "Y(L+t) - Y(t)": calc_df["Selisih"],
            "At (level)": calc_df["At"],
            "Tt (tren)": calc_df["Tt"],
            "St (musiman)": calc_df["St"],
            "Forecast": calc_df["Forecast"],
            "Error (Y-F)": calc_df["Error"],
            "ABS Error": calc_df["ABS_Error"],
            "Error^2": calc_df["Error2"],
            "APE (%)": calc_df["APE"],
            "m": pd.Series(
                [pd.NA if pd.isna(v) else int(round(float(v))) for v in calc_df["m"]],
                dtype="Int64",
            ),
            "Keterangan": calc_df["Keterangan"],
        }
    )
    return out


def grid_search_vectorized(
    y_train: np.ndarray | list[float],
    y_test: np.ndarray | list[float] | None = None,
    season_length: int = 12,
    model_type: ModelType = "additive",
    step: float = 0.01,
    top_n: int = 10,
    progress_callback: Callable[[float], None] | None = None,
) -> GridSearchResult:
    """Cari kombinasi (alpha, beta, gamma) dengan MSE data latih terkecil secara tervektorisasi.

    Menggunakan NumPy ber-chunk (ring buffer ukuran K x L) agar hemat memori (< 20 MB)
    sekalipun untuk 970.299 kombinasi pada langkah 0,01.
    """
    start_time = time.perf_counter()
    y_tr = _validate_series(np.asarray(y_train, dtype=np.float64), season_length, model_type)
    L = int(season_length)
    n_train = len(y_tr)

    if y_test is not None and len(y_test) > 0:
        y_te = np.asarray(y_test, dtype=np.float64)
        if model_type == "multiplicative" and np.any(y_te <= 0):
            raise ValueError("Data uji mengandung nilai <= 0 yang tidak valid untuk model multiplikatif.")
    else:
        y_te = np.array([], dtype=np.float64)

    init = init_components(y_tr, season_length=L, model_type=model_type)
    vals = np.round(np.arange(0.01, 0.99 + 1e-9, step), 4)
    vals = vals[(vals > 0.0) & (vals < 1.0)]

    aa, bb, gg = np.meshgrid(vals, vals, vals, indexing="ij")
    a_all = aa.ravel()
    b_all = bb.ravel()
    g_all = gg.ravel()
    total_comb = len(a_all)

    chunk_size = 25000
    n_eval = float(n_train - L)
    keep_k = min(max(top_n, 1), total_comb)

    cand_mse: list[np.ndarray] = []
    cand_idx: list[np.ndarray] = []

    for start in range(0, total_comb, chunk_size):
        end = min(start + chunk_size, total_comb)
        k = end - start

        a = a_all[start:end]
        b = b_all[start:end]
        g = g_all[start:end]
        oma = 1.0 - a
        omb = 1.0 - b
        omg = 1.0 - g

        lvl = np.full(k, init.a_init, dtype=np.float64)
        trd = np.full(k, init.t_init, dtype=np.float64)
        s_buf = np.tile(init.s_init, (k, 1))
        sum_sq = np.zeros(k, dtype=np.float64)

        if model_type == "additive":
            for t in range(L, n_train):
                idx = t % L
                s_prev = s_buf[:, idx]
                y_t = y_tr[t]
                lt_prev = lvl + trd
                f_t = lt_prev + s_prev
                a_t = a * (y_t - s_prev) + oma * lt_prev
                tr_t = b * (a_t - lvl) + omb * trd
                s_t = g * (y_t - a_t) + omg * s_prev
                err = y_t - f_t
                sum_sq += err * err
                lvl = a_t
                trd = tr_t
                s_buf[:, idx] = s_t
        else:
            for t in range(L, n_train):
                idx = t % L
                s_prev = s_buf[:, idx]
                y_t = y_tr[t]
                lt_prev = lvl + trd
                f_t = lt_prev * s_prev
                a_t = a * (y_t / s_prev) + oma * lt_prev
                tr_t = b * (a_t - lvl) + omb * trd
                with np.errstate(divide="ignore", invalid="ignore"):
                    s_t = g * (y_t / a_t) + omg * s_prev
                err = y_t - f_t
                sum_sq += err * err
                lvl = a_t
                trd = tr_t
                s_buf[:, idx] = s_t

        mse_chunk = sum_sq / n_eval
        # Abaikan NaN/Inf jika muncul pada pembagian multiplikatif ekstrem
        mse_safe = np.where(np.isfinite(mse_chunk), mse_chunk, np.inf)

        local_k = min(keep_k, k)
        part = np.argpartition(mse_safe, local_k - 1)[:local_k]
        cand_mse.append(mse_safe[part])
        cand_idx.append(start + part)

        if progress_callback is not None:
            progress_callback(end / total_comb)

    all_cand_mse = np.concatenate(cand_mse)
    all_cand_idx = np.concatenate(cand_idx)
    order = np.argsort(all_cand_mse)[:keep_k]
    top_indices = all_cand_idx[order]

    y_full = np.concatenate([y_tr, y_te]) if len(y_te) > 0 else y_tr
    rows = []
    for rank, g_idx in enumerate(top_indices, start=1):
        al = float(a_all[g_idx])
        be = float(b_all[g_idx])
        ga = float(g_all[g_idx])
        ev = evaluate_model(y_full, n_train=n_train, alpha=al, beta=be, gamma=ga, season_length=L, model_type=model_type)
        rows.append(
            {
                "Peringkat": rank,
                "Alpha": al,
                "Beta": be,
                "Gamma": ga,
                "MSE Latih": ev.train_metrics.mse,
                "RMSE Latih": ev.train_metrics.rmse,
                "MAPE Latih (%)": ev.train_metrics.mape,
                "MSE Uji": ev.test_metrics.mse if ev.test_metrics else np.nan,
                "MAPE Uji (%)": ev.test_metrics.mape if ev.test_metrics else np.nan,
                "Kategori Uji": ev.test_metrics.lewis if ev.test_metrics else "-",
            }
        )

    top_df = pd.DataFrame(rows)
    elapsed = time.perf_counter() - start_time
    best_row = rows[0]

    return GridSearchResult(
        model_type=model_type,
        best_alpha=best_row["Alpha"],
        best_beta=best_row["Beta"],
        best_gamma=best_row["Gamma"],
        best_mse_train=best_row["MSE Latih"],
        best_mape_train=best_row["MAPE Latih (%)"],
        best_mse_test=None if np.isnan(best_row["MSE Uji"]) else float(best_row["MSE Uji"]),
        best_mape_test=None if np.isnan(best_row["MAPE Uji (%)"]) else float(best_row["MAPE Uji (%)"]),
        top_results=top_df,
        total_combinations=total_comb,
        elapsed_seconds=elapsed,
        step=float(step),
    )


def format_id_number(value: float | int | None, decimals: int = 2) -> str:
    """Format angka ke gaya Indonesia (pemisah ribuan titik, desimal koma)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "-"
    formatted = f"{float(value):,.{decimals}f}"
    return formatted.replace(",", "X").replace(".", ",").replace("X", ".")

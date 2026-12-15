"""Vercel Python Serverless API handler untuk metode Holt-Winters.

Menyediakan endpoint JSON, parsing CSV/Excel, serta ekspor .xlsx/.csv
menggunakan core/holtwinters.py dan core/excel_export.py.
"""

from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler
from io import BytesIO
import json
import math
from pathlib import Path
import sys
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.excel_export import create_forecast_excel, create_holt_winters_excel
from core.holtwinters import (
    NAMA_BULAN_ID,
    build_calculation_table,
    evaluate_model,
    forecast_m,
    format_csv_calculation_table,
    grid_search_vectorized,
    metrics,
    naive_seasonal,
)

SAMPLE_CSV_PATH = ROOT_DIR / "data" / "gorontalo_berangkat.csv"


def _clean_num(val: Any) -> float | None:
    """Konversi angka ke float aman JSON (NaN/Inf -> None)."""
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def _clean_list(arr: np.ndarray | list[Any]) -> list[float | None]:
    """Konversi array NumPy ke list JSON-aman."""
    return [_clean_num(v) for v in arr]


def _parse_dates_values(payload: dict[str, Any]) -> tuple[pd.DatetimeIndex, np.ndarray, list[str]]:
    """Ambil dan validasi tanggal + nilai dari JSON payload."""
    dates_raw = payload.get("dates", [])
    values_raw = payload.get("values", [])
    labels_raw = payload.get("labels") or []

    if len(dates_raw) != len(values_raw) or len(dates_raw) == 0:
        raise ValueError("Data tanggal dan nilai harus memiliki panjang yang sama dan tidak kosong.")

    dt = pd.to_datetime(dates_raw, errors="coerce")
    if dt.isna().any():
        raise ValueError("Terdapat format tanggal yang tidak valid.")

    vals = pd.to_numeric(values_raw, errors="coerce")
    if np.isnan(vals).any():
        raise ValueError("Terdapat nilai yang kosong atau bukan angka.")

    df = pd.DataFrame(
        {
            "tanggal": dt,
            "nilai": vals.astype(float),
            "keterangan": [
                str(labels_raw[i]) if i < len(labels_raw) else str(payload.get("value_label", "Nilai"))
                for i in range(len(dates_raw))
            ],
        }
    ).sort_values("tanggal").reset_index(drop=True)

    return pd.DatetimeIndex(df["tanggal"]), df["nilai"].to_numpy(dtype=np.float64), df["keterangan"].tolist()


def handle_sample() -> tuple[int, bytes, str]:
    """Muat data contoh Gorontalo."""
    df = pd.read_csv(SAMPLE_CSV_PATH)
    df["tanggal"] = pd.to_datetime(df["tanggal"])
    df = df.sort_values("tanggal").reset_index(drop=True)
    body = {
        "dates": [d.strftime("%Y-%m-%d") for d in df["tanggal"]],
        "values": [float(v) for v in df["penumpang"]],
        "labels": ["Penumpang berangkat"] * len(df),
        "value_label": "Penumpang berangkat",
        "unit_label": "orang",
        "dataset_name": "Gorontalo (60 bln)",
        "is_sample": True,
    }
    return 200, json.dumps(body, allow_nan=False).encode("utf-8"), "application/json"


def handle_evaluate(payload: dict[str, Any]) -> tuple[int, bytes, str]:
    """Jalankan perhitungan Holt-Winters, pembanding, dan ramalan masa depan."""
    dt, y_all, labels = _parse_dates_values(payload)
    n_total = len(y_all)
    L = int(payload.get("season_length", 12))
    if L < 2:
        raise ValueError("Panjang musim (L) minimal 2.")
    if n_total < 2 * L:
        raise ValueError(f"Jumlah data ({n_total} bulan) kurang dari minimal 2 × L = {2 * L} bulan.")

    n_train = int(payload.get("n_train", max(2 * L, round(0.8 * n_total))))
    n_train = min(max(2 * L, n_train), n_total)
    n_test = n_total - n_train
    horizon = max(1, min(24, int(payload.get("horizon", 12))))

    has_non_pos = bool(np.any(y_all <= 0))
    model_type = str(payload.get("model_type", "additive"))
    if model_type == "multiplicative" and has_non_pos:
        model_type = "additive"

    alpha = float(payload.get("alpha", 0.72 if model_type == "additive" else 0.66))
    beta = float(payload.get("beta", 0.01))
    gamma = float(payload.get("gamma", 0.99))

    ev = evaluate_model(y_all, n_train, alpha, beta, gamma, season_length=L, model_type=model_type)  # type: ignore[arg-type]
    calc_df = build_calculation_table(dt, y_all, ev)

    # Latih ulang seluruh data untuk ramalan masa depan
    ev_full = evaluate_model(y_all, n_total, alpha, beta, gamma, season_length=L, model_type=model_type)  # type: ignore[arg-type]
    res_full = ev_full.train_result
    future_fc = forecast_m(
        last_level=float(res_full.level[-1]),
        last_trend=float(res_full.trend[-1]),
        last_seasonals=res_full.seasonal[-L:],
        horizon=horizon,
        model_type=model_type,  # type: ignore[arg-type]
        season_length=L,
    )
    last_dt = pd.Timestamp(dt[-1])
    future_dates = pd.date_range(start=last_dt + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")

    # Pembanding: Aditif vs Multiplikatif vs Naif Musiman
    a_add = float(payload.get("alpha_add", alpha if model_type == "additive" else 0.72))
    b_add = float(payload.get("beta_add", beta if model_type == "additive" else 0.01))
    g_add = float(payload.get("gamma_add", gamma if model_type == "additive" else 0.99))
    ev_add = ev if model_type == "additive" else evaluate_model(y_all, n_train, a_add, b_add, g_add, L, "additive")

    ev_mul = None
    if not has_non_pos:
        a_mul = float(payload.get("alpha_mul", alpha if model_type == "multiplicative" else 0.66))
        b_mul = float(payload.get("beta_mul", beta if model_type == "multiplicative" else 0.01))
        g_mul = float(payload.get("gamma_mul", gamma if model_type == "multiplicative" else 0.99))
        ev_mul = ev if model_type == "multiplicative" else evaluate_model(y_all, n_train, a_mul, b_mul, g_mul, L, "multiplicative")

    naive_m = None
    if n_test > 0:
        naive_fc = naive_seasonal(y_all, n_train=n_train, season_length=L)
        naive_m = metrics(y_all[n_train:], naive_fc)

    def _metrics_dict(m: Any) -> dict[str, Any] | None:
        if m is None:
            return None
        return {
            "mse": _clean_num(m.mse),
            "rmse": _clean_num(m.rmse),
            "mae": _clean_num(m.mae),
            "mape": _clean_num(m.mape),
            "lewis": m.lewis,
        }

    # Format tabel perhitungan ke JSON bersih
    table_rows = []
    for i in range(n_total):
        table_rows.append(
            {
                "tahun": None if pd.isna(calc_df.loc[i, "Tahun"]) else int(calc_df.loc[i, "Tahun"]),
                "tahun_penuh": int(calc_df.loc[i, "Tahun_Penuh"]),
                "bulan": str(calc_df.loc[i, "Bulan"]),
                "tanggal": dt[i].strftime("%Y-%m-%d"),
                "y": float(calc_df.loc[i, "Y"]),
                "periode": int(calc_df.loc[i, "Periode"]),
                "selisih": _clean_num(calc_df.loc[i, "Selisih"]),
                "at": _clean_num(calc_df.loc[i, "At"]),
                "tt": _clean_num(calc_df.loc[i, "Tt"]),
                "st": _clean_num(calc_df.loc[i, "St"]),
                "forecast": _clean_num(calc_df.loc[i, "Forecast"]),
                "error": _clean_num(calc_df.loc[i, "Error"]),
                "abs_error": _clean_num(calc_df.loc[i, "ABS_Error"]),
                "error2": _clean_num(calc_df.loc[i, "Error2"]),
                "ape": _clean_num(calc_df.loc[i, "APE"]),
                "m": None if pd.isna(calc_df.loc[i, "m"]) else int(round(float(calc_df.loc[i, "m"]))),
                "keterangan": str(calc_df.loc[i, "Keterangan"]),
                "label": labels[i],
            }
        )

    future_rows = [
        {
            "tanggal": d.strftime("%Y-%m-%d"),
            "tahun": int(d.year),
            "bulan": NAMA_BULAN_ID[int(d.month) - 1],
            "bulan_tahun": f"{NAMA_BULAN_ID[int(d.month) - 1]} {int(d.year)}",
            "periode": n_total + idx + 1,
            "m": idx + 1,
            "ramalan": float(future_fc[idx]),
        }
        for idx, d in enumerate(future_dates)
    ]

    comparison = [
        {
            "key": "additive",
            "name": f"Aditif ({a_add:.2f} / {b_add:.2f} / {g_add:.2f})".replace(".", ","),
            "train": _metrics_dict(ev_add.train_metrics),
            "test": _metrics_dict(ev_add.test_metrics),
            "active": model_type == "additive",
        }
    ]
    if ev_mul is not None:
        comparison.append(
            {
                "key": "multiplicative",
                "name": f"Multiplikatif ({ev_mul.alpha:.2f} / {ev_mul.beta:.2f} / {ev_mul.gamma:.2f})".replace(".", ","),
                "train": _metrics_dict(ev_mul.train_metrics),
                "test": _metrics_dict(ev_mul.test_metrics),
                "active": model_type == "multiplicative",
            }
        )
    if naive_m is not None:
        comparison.append(
            {
                "key": "naive",
                "name": "Naif musiman (pembanding)",
                "train": None,
                "test": _metrics_dict(naive_m),
                "active": False,
            }
        )

    resp = {
        "can_multiplicative": not has_non_pos,
        "model_type": model_type,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "season_length": L,
        "n_total": n_total,
        "n_train": n_train,
        "n_test": n_test,
        "horizon": horizon,
        "init": {
            "a_init": float(ev.train_result.init.a_init),
            "t_init": float(ev.train_result.init.t_init),
            "s_init": _clean_list(ev.train_result.init.s_init),
            "diff": _clean_list(ev.train_result.init.diff),
        },
        "train_metrics": _metrics_dict(ev.train_metrics),
        "test_metrics": _metrics_dict(ev.test_metrics),
        "naive_metrics": _metrics_dict(naive_m),
        "table": table_rows,
        "future": future_rows,
        "comparison": comparison,
    }
    return 200, json.dumps(resp, allow_nan=False).encode("utf-8"), "application/json"


def handle_grid_search(payload: dict[str, Any]) -> tuple[int, bytes, str]:
    """Jalankan Grid Search tervektorisasi untuk mencari alpha, beta, gamma terbaik."""
    _, y_all, _ = _parse_dates_values(payload)
    L = int(payload.get("season_length", 12))
    n_total = len(y_all)
    n_train = min(max(2 * L, int(payload.get("n_train", max(2 * L, round(0.8 * n_total))))), n_total)
    model_type = str(payload.get("model_type", "additive"))
    step = float(payload.get("step", 0.01))
    if step not in (0.01, 0.02, 0.05):
        step = 0.01

    gs = grid_search_vectorized(
        y_train=y_all[:n_train],
        y_test=y_all[n_train:] if n_train < n_total else None,
        season_length=L,
        model_type=model_type,  # type: ignore[arg-type]
        step=step,
        top_n=10,
    )

    top_rows = []
    for _, r in gs.top_results.iterrows():
        top_rows.append(
            {
                "rank": int(r["Peringkat"]),
                "alpha": float(r["Alpha"]),
                "beta": float(r["Beta"]),
                "gamma": float(r["Gamma"]),
                "mse_train": _clean_num(r["MSE Latih"]),
                "rmse_train": _clean_num(r["RMSE Latih"]),
                "mape_train": _clean_num(r["MAPE Latih (%)"]),
                "mse_test": _clean_num(r["MSE Uji"]),
                "mape_test": _clean_num(r["MAPE Uji (%)"]),
                "lewis_test": str(r["Kategori Uji"]),
            }
        )

    resp = {
        "model_type": gs.model_type,
        "best_alpha": float(gs.best_alpha),
        "best_beta": float(gs.best_beta),
        "best_gamma": float(gs.best_gamma),
        "best_mse_train": _clean_num(gs.best_mse_train),
        "best_mape_train": _clean_num(gs.best_mape_train),
        "best_mse_test": _clean_num(gs.best_mse_test),
        "best_mape_test": _clean_num(gs.best_mape_test),
        "total_combinations": int(gs.total_combinations),
        "elapsed_seconds": float(gs.elapsed_seconds),
        "step": float(gs.step),
        "top_results": top_rows,
    }
    return 200, json.dumps(resp, allow_nan=False).encode("utf-8"), "application/json"


def handle_export_excel(payload: dict[str, Any]) -> tuple[int, bytes, str]:
    """Hasilkan file Excel .xlsx (lengkap 2 sheet, khusus hitungan, atau khusus ramalan)."""
    dt, y_all, _ = _parse_dates_values(payload)
    n_total = len(y_all)
    L = int(payload.get("season_length", 12))
    n_train = min(max(2 * L, int(payload.get("n_train", max(2 * L, round(0.8 * n_total))))), n_total)
    model_type = str(payload.get("model_type", "additive"))
    alpha = float(payload.get("alpha", 0.72))
    beta = float(payload.get("beta", 0.01))
    gamma = float(payload.get("gamma", 0.99))
    horizon = max(1, min(24, int(payload.get("horizon", 12))))
    value_label = str(payload.get("value_label", "Nilai"))
    source_note = str(payload.get("source_note", ""))
    kind = str(payload.get("kind", "full"))

    if kind == "forecast":
        ev = evaluate_model(y_all, n_train, alpha, beta, gamma, season_length=L, model_type=model_type)  # type: ignore[arg-type]
        data_bytes = create_forecast_excel(
            dates=dt,
            y_all=y_all,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            season_length=L,
            model_type=model_type,  # type: ignore[arg-type]
            value_label=value_label,
            horizon=horizon,
            mse_train=ev.train_metrics.mse,
            mape_train=ev.train_metrics.mape,
            mse_test=ev.test_metrics.mse if ev.test_metrics else None,
            mape_test=ev.test_metrics.mape if ev.test_metrics else None,
            lewis=ev.test_metrics.lewis if ev.test_metrics else ev.train_metrics.lewis,
        )
    else:
        data_bytes = create_holt_winters_excel(
            dates=dt,
            y_all=y_all,
            n_train=n_train,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            season_length=L,
            model_type=model_type,  # type: ignore[arg-type]
            value_label=value_label,
            source_note=source_note,
            horizon=0 if kind == "calc" else horizon,
        )
    return 200, data_bytes, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def handle_export_csv(payload: dict[str, Any]) -> tuple[int, bytes, str]:
    """Hasilkan file CSV (tabel perhitungan atau ramalan ke depan)."""
    dt, y_all, _ = _parse_dates_values(payload)
    n_total = len(y_all)
    L = int(payload.get("season_length", 12))
    n_train = min(max(2 * L, int(payload.get("n_train", max(2 * L, round(0.8 * n_total))))), n_total)
    model_type = str(payload.get("model_type", "additive"))
    alpha = float(payload.get("alpha", 0.72))
    beta = float(payload.get("beta", 0.01))
    gamma = float(payload.get("gamma", 0.99))
    horizon = max(1, min(24, int(payload.get("horizon", 12))))
    kind = str(payload.get("kind", "calc"))

    if kind == "forecast":
        ev_full = evaluate_model(y_all, n_total, alpha, beta, gamma, season_length=L, model_type=model_type)  # type: ignore[arg-type]
        res = ev_full.train_result
        fc = forecast_m(
            float(res.level[-1]),
            float(res.trend[-1]),
            res.seasonal[-L:],
            horizon=horizon,
            model_type=model_type,  # type: ignore[arg-type]
            season_length=L,
        )
        future_dates = pd.date_range(start=pd.Timestamp(dt[-1]) + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
        out_df = pd.DataFrame(
            {
                "Tahun": future_dates.year.astype(int),
                "Bulan": [NAMA_BULAN_ID[int(d.month) - 1] for d in future_dates],
                "Bulan_Tahun": [f"{NAMA_BULAN_ID[int(d.month) - 1]} {int(d.year)}" for d in future_dates],
                "Periode": np.arange(n_total + 1, n_total + horizon + 1, dtype=int),
                "m": np.arange(1, horizon + 1, dtype=int),
                "Ramalan": fc,
            }
        )
    else:
        ev = evaluate_model(y_all, n_train, alpha, beta, gamma, season_length=L, model_type=model_type)  # type: ignore[arg-type]
        out_df = format_csv_calculation_table(build_calculation_table(dt, y_all, ev))

    return 200, out_df.to_csv(index=False).encode("utf-8-sig"), "text/csv; charset=utf-8"


def handle_parse_file(payload: dict[str, Any]) -> tuple[int, bytes, str]:
    """Baca file CSV atau Excel base64 dari browser lalu deteksi kolom tanggal & nilai."""
    filename = str(payload.get("filename", "")).lower()
    raw_b64 = str(payload.get("content_base64", ""))
    raw_bytes = base64.b64decode(raw_b64)

    if filename.endswith(".csv"):
        text_head = raw_bytes[:2048].decode("utf-8", errors="ignore")
        sep = ";" if text_head.count(";") > text_head.count(",") else ","
        df = pd.read_csv(BytesIO(raw_bytes), sep=sep)
    elif filename.endswith(".xlsx"):
        df = pd.read_excel(BytesIO(raw_bytes), engine="openpyxl")
    else:
        raise ValueError("Format file harus .csv atau .xlsx.")

    if df.empty or len(df.columns) < 2:
        raise ValueError("File harus berisi minimal 2 kolom (tanggal dan nilai).")

    cols = [str(c) for c in df.columns]
    date_col = cols[0]
    for c in cols:
        if any(k in c.lower() for k in ("tanggal", "date", "bulan", "periode", "waktu", "time")):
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

    # Jika user sudah memilih kolom spesifik, gunakan itu
    date_col = str(payload.get("date_col") or date_col)
    val_col = str(payload.get("val_col") or val_col)

    p_dates = pd.to_datetime(df[date_col], errors="coerce")
    raw_v = df[val_col]
    if raw_v.dtype == object:
        raw_v = raw_v.astype(str).str.replace(",", ".", regex=False)
    p_vals = pd.to_numeric(raw_v, errors="coerce")

    valid_mask = p_dates.notna() & p_vals.notna()
    if not valid_mask.any():
        raise ValueError("Tidak ada baris tanggal dan angka yang valid pada kolom terpilih.")

    clean_df = pd.DataFrame(
        {
            "tanggal": p_dates[valid_mask],
            "nilai": p_vals[valid_mask].astype(float),
        }
    ).sort_values("tanggal").reset_index(drop=True)

    resp = {
        "columns": cols,
        "date_col": date_col,
        "val_col": val_col,
        "dates": [d.strftime("%Y-%m-%d") for d in clean_df["tanggal"]],
        "values": [float(v) for v in clean_df["nilai"]],
        "dropped_rows": int((~valid_mask).sum()),
    }
    return 200, json.dumps(resp, allow_nan=False).encode("utf-8"), "application/json"


def dispatch_request(method: str, path: str, body_bytes: bytes = b"") -> tuple[int, bytes, str]:
    """Router terpusat untuk GET/POST API (dipakai Vercel handler dan pengujian lokal)."""
    clean_path = urlparse(path).path.rstrip("/")

    if method == "GET":
        if clean_path == "/api/health":
            return 200, json.dumps({"status": "ok"}).encode("utf-8"), "application/json"
        if clean_path == "/api/sample":
            return handle_sample()
        return 404, json.dumps({"error": f"Endpoint tidak ditemukan: {clean_path}"}).encode("utf-8"), "application/json"

    if method == "POST":
        try:
            payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
        except json.JSONDecodeError:
            return 400, json.dumps({"error": "Body JSON tidak valid."}).encode("utf-8"), "application/json"

        try:
            if clean_path == "/api/evaluate":
                return handle_evaluate(payload)
            if clean_path == "/api/grid-search":
                return handle_grid_search(payload)
            if clean_path == "/api/export-excel":
                return handle_export_excel(payload)
            if clean_path == "/api/export-csv":
                return handle_export_csv(payload)
            if clean_path == "/api/parse-file":
                return handle_parse_file(payload)
            return 404, json.dumps({"error": f"Endpoint tidak ditemukan: {clean_path}"}).encode("utf-8"), "application/json"
        except Exception as exc:
            return 400, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json"

    return 405, json.dumps({"error": "Metode HTTP tidak didukung."}).encode("utf-8"), "application/json"


class handler(BaseHTTPRequestHandler):
    """Entrypoint serverless function standar Vercel (@vercel/python)."""

    def _send(self, status: int, content: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:  # noqa: N802
        status, content, ctype = dispatch_request("GET", self.path)
        self._send(status, content, ctype)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(length) if length > 0 else b""
        status, content, ctype = dispatch_request("POST", self.path, body)
        self._send(status, content, ctype)

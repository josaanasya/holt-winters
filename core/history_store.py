"""Penyimpanan riwayat (track record) analisis Holt-Winters menggunakan SQLite lokal."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sqlite3
from typing import Any

import pandas as pd

DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "data" / "riwayat_hw.db"


def _resolve_db_path(db_path: Path | str | None) -> Path:
    """Kembalikan path database aktif (mendukung override DEFAULT_DB_PATH saat pengujian)."""
    return Path(DEFAULT_DB_PATH if db_path is None else db_path)


def init_db(db_path: Path | str | None = None) -> None:
    """Buat tabel riwayat_analisis jika belum tersedia."""
    path = _resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS riwayat_analisis (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                action_type TEXT NOT NULL,
                dataset_name TEXT NOT NULL,
                value_label TEXT NOT NULL,
                unit_label TEXT NOT NULL,
                model_type TEXT NOT NULL,
                alpha REAL NOT NULL,
                beta REAL NOT NULL,
                gamma REAL NOT NULL,
                season_length INTEGER NOT NULL,
                n_train INTEGER NOT NULL,
                n_test INTEGER NOT NULL,
                horizon INTEGER NOT NULL,
                mse_train REAL NOT NULL,
                mape_train REAL NOT NULL,
                mse_test REAL,
                mape_test REAL,
                next_forecast REAL,
                next_label TEXT,
                lewis TEXT NOT NULL,
                dataset_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _serialize_dataset(df: pd.DataFrame) -> str:
    """Ubah DataFrame ['tanggal', 'nilai', 'keterangan'] menjadi string JSON ringkas."""
    records = []
    for _, row in df.iterrows():
        dt_str = pd.Timestamp(row["tanggal"]).strftime("%Y-%m-%d")
        records.append(
            {
                "tanggal": dt_str,
                "nilai": float(row["nilai"]),
                "keterangan": str(row.get("keterangan", "")),
            }
        )
    return json.dumps(records, ensure_ascii=False)


def deserialize_dataset(dataset_json: str) -> pd.DataFrame:
    """Kembalikan string JSON riwayat menjadi DataFrame standar."""
    records = json.loads(dataset_json)
    df = pd.DataFrame(records)
    df["tanggal"] = pd.to_datetime(df["tanggal"])
    df["nilai"] = pd.to_numeric(df["nilai"], errors="coerce")
    if "keterangan" not in df.columns:
        df["keterangan"] = "Nilai"
    return df[["tanggal", "nilai", "keterangan"]].sort_values("tanggal").reset_index(drop=True)


def save_history_entry(
    df: pd.DataFrame,
    action_type: str,
    dataset_name: str,
    value_label: str,
    unit_label: str,
    model_type: str,
    alpha: float,
    beta: float,
    gamma: float,
    season_length: int,
    n_train: int,
    n_test: int,
    horizon: int,
    mse_train: float,
    mape_train: float,
    mse_test: float | None,
    mape_test: float | None,
    next_forecast: float | None,
    next_label: str,
    lewis: str,
    db_path: Path | str | None = None,
) -> int:
    """Simpan satu catatan pencarian/prediksi ke riwayat SQLite.

    Jika entri terbaru memiliki konfigurasi dan dataset yang persis sama,
    perbarui waktunya saja agar daftar riwayat tidak penuh duplikat.
    """
    path = _resolve_db_path(db_path)
    init_db(path)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ds_json = _serialize_dataset(df)

    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        last = conn.execute(
            "SELECT * FROM riwayat_analisis ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if last is not None:
            same_cfg = (
                last["action_type"] == action_type
                and last["dataset_name"] == dataset_name
                and last["model_type"] == model_type
                and abs(float(last["alpha"]) - float(alpha)) < 1e-9
                and abs(float(last["beta"]) - float(beta)) < 1e-9
                and abs(float(last["gamma"]) - float(gamma)) < 1e-9
                and int(last["season_length"]) == int(season_length)
                and int(last["n_train"]) == int(n_train)
                and int(last["horizon"]) == int(horizon)
                and last["dataset_json"] == ds_json
            )
            if same_cfg:
                conn.execute(
                    "UPDATE riwayat_analisis SET created_at = ? WHERE id = ?",
                    (now_str, int(last["id"])),
                )
                conn.commit()
                return int(last["id"])

        cur = conn.execute(
            """
            INSERT INTO riwayat_analisis (
                created_at, action_type, dataset_name, value_label, unit_label,
                model_type, alpha, beta, gamma, season_length, n_train, n_test,
                horizon, mse_train, mape_train, mse_test, mape_test,
                next_forecast, next_label, lewis, dataset_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_str,
                action_type,
                dataset_name,
                value_label,
                unit_label,
                model_type,
                float(alpha),
                float(beta),
                float(gamma),
                int(season_length),
                int(n_train),
                int(n_test),
                int(horizon),
                float(mse_train),
                float(mape_train),
                None if mse_test is None else float(mse_test),
                None if mape_test is None else float(mape_test),
                None if next_forecast is None else float(next_forecast),
                next_label,
                lewis,
                ds_json,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_history(
    limit: int = 100,
    search: str = "",
    model_filter: str = "Semua",
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Ambil daftar riwayat terbaru dengan filter pencarian dan jenis model."""
    path = _resolve_db_path(db_path)
    init_db(path)
    query = "SELECT * FROM riwayat_analisis WHERE 1=1"
    params: list[Any] = []

    if search.strip():
        like = f"%{search.strip()}%"
        query += " AND (dataset_name LIKE ? OR value_label LIKE ? OR action_type LIKE ? OR lewis LIKE ?)"
        params.extend([like, like, like, like])

    if model_filter == "Aditif":
        query += " AND model_type = 'additive'"
    elif model_filter == "Multiplikatif":
        query += " AND model_type = 'multiplicative'"

    query += " ORDER BY id DESC LIMIT ?"
    params.append(int(limit))

    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]


def get_history_entry(entry_id: int, db_path: Path | str | None = None) -> dict[str, Any] | None:
    """Ambil satu entri riwayat berdasarkan ID."""
    path = _resolve_db_path(db_path)
    init_db(path)
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM riwayat_analisis WHERE id = ?", (int(entry_id),)).fetchone()
        return dict(row) if row is not None else None


def delete_history_entry(entry_id: int, db_path: Path | str | None = None) -> None:
    """Hapus satu entri riwayat berdasarkan ID."""
    path = _resolve_db_path(db_path)
    init_db(path)
    with sqlite3.connect(path) as conn:
        conn.execute("DELETE FROM riwayat_analisis WHERE id = ?", (int(entry_id),))
        conn.commit()


def clear_history(db_path: Path | str | None = None) -> None:
    """Hapus seluruh catatan riwayat."""
    path = _resolve_db_path(db_path)
    init_db(path)
    with sqlite3.connect(path) as conn:
        conn.execute("DELETE FROM riwayat_analisis")
        conn.commit()

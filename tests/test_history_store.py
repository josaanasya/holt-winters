"""Pengujian penyimpanan riwayat (track record) SQLite."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from core.history_store import (
    clear_history,
    delete_history_entry,
    deserialize_dataset,
    get_history_entry,
    list_history,
    save_history_entry,
)


def test_history_crud_and_deduplication(tmp_path: Path) -> None:
    """Pastikan simpan, baca, muat ulang dataset, deduplikasi, dan hapus riwayat bekerja."""
    db_file = tmp_path / "test_riwayat.db"
    df = pd.DataFrame(
        {
            "tanggal": pd.date_range("2020-01-01", periods=24, freq="MS"),
            "nilai": [100.0 + i for i in range(24)],
            "keterangan": ["Penjualan"] * 24,
        }
    )

    id1 = save_history_entry(
        df=df,
        action_type="Prediksi HW",
        dataset_name="Penjualan (24 bln)",
        value_label="Penjualan",
        unit_label="unit",
        model_type="additive",
        alpha=0.5,
        beta=0.1,
        gamma=0.3,
        season_length=12,
        n_train=18,
        n_test=6,
        horizon=12,
        mse_train=120.5,
        mape_train=4.2,
        mse_test=150.0,
        mape_test=5.1,
        next_forecast=125.0,
        next_label="Jan 2022",
        lewis="Sangat baik",
        db_path=db_file,
    )

    # Simpan identik berurutan tidak membuat duplikat baru
    id2 = save_history_entry(
        df=df,
        action_type="Prediksi HW",
        dataset_name="Penjualan (24 bln)",
        value_label="Penjualan",
        unit_label="unit",
        model_type="additive",
        alpha=0.5,
        beta=0.1,
        gamma=0.3,
        season_length=12,
        n_train=18,
        n_test=6,
        horizon=12,
        mse_train=120.5,
        mape_train=4.2,
        mse_test=150.0,
        mape_test=5.1,
        next_forecast=125.0,
        next_label="Jan 2022",
        lewis="Sangat baik",
        db_path=db_file,
    )
    assert id1 == id2
    assert len(list_history(db_path=db_file)) == 1

    # Simpan parameter berbeda -> menambah baris baru
    id3 = save_history_entry(
        df=df,
        action_type="Grid Search",
        dataset_name="Penjualan (24 bln)",
        value_label="Penjualan",
        unit_label="unit",
        model_type="multiplicative",
        alpha=0.66,
        beta=0.01,
        gamma=0.99,
        season_length=12,
        n_train=18,
        n_test=6,
        horizon=12,
        mse_train=90.0,
        mape_train=3.5,
        mse_test=110.0,
        mape_test=4.0,
        next_forecast=126.0,
        next_label="Jan 2022",
        lewis="Sangat baik",
        db_path=db_file,
    )
    assert id3 > id1
    assert len(list_history(model_filter="Multiplikatif", db_path=db_file)) == 1

    entry = get_history_entry(id1, db_path=db_file)
    assert entry is not None
    restored = deserialize_dataset(entry["dataset_json"])
    assert len(restored) == 24
    assert restored["nilai"].iloc[0] == 100.0

    delete_history_entry(id1, db_path=db_file)
    assert len(list_history(db_path=db_file)) == 1

    clear_history(db_path=db_file)
    assert len(list_history(db_path=db_file)) == 0

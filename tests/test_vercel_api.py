"""Pengujian seluruh endpoint API serverless Vercel (api/index.py) dan aset statis."""

from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from api.index import dispatch_request

ROOT = Path(__file__).resolve().parents[1]


def test_vercel_static_files_and_config_present() -> None:
    """Pastikan file konfigurasi Vercel dan aset frontend statis tersedia dan valid."""
    vcfg = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))
    assert vcfg["rewrites"][0]["destination"] == "/api/index"
    assert (ROOT / "public" / "index.html").is_file()
    assert (ROOT / "public" / "styles.css").is_file()
    assert (ROOT / "public" / "app.js").is_file()


def test_vercel_api_sample_evaluate_grid_and_exports() -> None:
    """Uji end-to-end seluruh endpoint /api/* termasuk uji emas dan ekspor Excel/CSV."""
    # 1. Health & Sample
    st_h, body_h, _ = dispatch_request("GET", "/api/health")
    assert st_h == 200
    assert json.loads(body_h)["status"] == "ok"

    st_s, body_s, _ = dispatch_request("GET", "/api/sample")
    assert st_s == 200
    sample = json.loads(body_s)
    assert len(sample["dates"]) == 60
    assert len(sample["values"]) == 60

    # 2. Evaluate (Uji Emas 1: Aditif 48/12)
    eval_payload = {
        "dates": sample["dates"],
        "values": sample["values"],
        "labels": sample["labels"],
        "value_label": sample["value_label"],
        "n_train": 48,
        "season_length": 12,
        "model_type": "additive",
        "alpha": 0.72,
        "beta": 0.01,
        "gamma": 0.99,
        "horizon": 12,
    }
    st_ev, body_ev, _ = dispatch_request("POST", "/api/evaluate", json.dumps(eval_payload).encode("utf-8"))
    assert st_ev == 200
    ev = json.loads(body_ev)
    assert ev["init"]["a_init"] == pytest.approx(20002.0, abs=1e-6)
    assert ev["init"]["t_init"] == pytest.approx(333.2431, abs=1e-4)
    assert ev["train_metrics"]["mse"] == pytest.approx(8277718.30, abs=0.01)
    assert ev["test_metrics"]["mape"] == pytest.approx(7.460, abs=0.001)
    assert round(ev["future"][0]["ramalan"]) == 16981
    assert round(ev["future"][1]["ramalan"]) == 15517

    # 3. Grid Search (step 0.05)
    gs_payload = {
        "dates": sample["dates"],
        "values": sample["values"],
        "season_length": 12,
        "n_train": 48,
        "model_type": "additive",
        "step": 0.05,
    }
    st_gs, body_gs, _ = dispatch_request("POST", "/api/grid-search", json.dumps(gs_payload).encode("utf-8"))
    assert st_gs == 200
    gs = json.loads(body_gs)
    assert len(gs["top_results"]) == 10
    assert gs["total_combinations"] == 8000

    # 4. Export Excel (full, calc, forecast)
    for kind, expected_sheets in (
        ("full", ["Holt-Winters", "Ramalan ke Depan"]),
        ("calc", ["Holt-Winters"]),
        ("forecast", ["Ramalan ke Depan"]),
    ):
        p_exp = {**eval_payload, "kind": kind}
        st_x, body_x, ctype_x = dispatch_request("POST", "/api/export-excel", json.dumps(p_exp).encode("utf-8"))
        assert st_x == 200
        assert "spreadsheetml" in ctype_x
        wb = openpyxl.load_workbook(BytesIO(body_x), data_only=False)
        assert wb.sheetnames == expected_sheets

    # 5. Export CSV (calc, forecast)
    for kind in ("calc", "forecast"):
        p_csv = {**eval_payload, "kind": kind}
        st_c, body_c, ctype_c = dispatch_request("POST", "/api/export-csv", json.dumps(p_csv).encode("utf-8"))
        assert st_c == 200
        assert "text/csv" in ctype_c
        assert len(body_c) > 100

    # 6. Parse File (CSV & XLSX upload)
    csv_text = "tanggal,nilai\n2020-01-01,100\n2020-02-01,120\n"
    st_p1, body_p1, _ = dispatch_request(
        "POST",
        "/api/parse-file",
        json.dumps({"filename": "uji.csv", "content_base64": base64.b64encode(csv_text.encode("utf-8")).decode("ascii")}).encode("utf-8"),
    )
    assert st_p1 == 200
    p1 = json.loads(body_p1)
    assert p1["values"] == [100.0, 120.0]

    buf_xl = BytesIO()
    pd.DataFrame({"Bulan": ["2021-01-01", "2021-02-01"], "Jumlah": [250, 300]}).to_excel(buf_xl, index=False)
    st_p2, body_p2, _ = dispatch_request(
        "POST",
        "/api/parse-file",
        json.dumps({"filename": "uji.xlsx", "content_base64": base64.b64encode(buf_xl.getvalue()).decode("ascii")}).encode("utf-8"),
    )
    assert st_p2 == 200
    p2 = json.loads(body_p2)
    assert p2["values"] == [250.0, 300.0]

"""Pengujian unit dan uji emas untuk modul Holt-Winters dan ekspor Excel."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re

import numpy as np
import openpyxl
import pandas as pd
import pytest

from core.excel_export import create_forecast_excel, create_holt_winters_excel
from core.holtwinters import (
    build_calculation_table,
    evaluate_model,
    forecast_m,
    format_csv_calculation_table,
    grid_search_vectorized,
    init_components,
    lewis_criteria,
    metrics,
    naive_seasonal,
    run_additive,
    run_multiplicative,
)

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "gorontalo_berangkat.csv"


def load_gorontalo() -> tuple[pd.Series, np.ndarray]:
    """Muat dataset contoh penumpang berangkat Bandara Gorontalo (60 bulan)."""
    df = pd.read_csv(DATA_PATH)
    return pd.to_datetime(df["tanggal"]), df["penumpang"].to_numpy(dtype=np.float64)


def _split_top_level_args(expr: str) -> list[str]:
    """Pisahkan argumen fungsi Excel berdasarkan koma di luar tanda kurung/kutip."""
    args: list[str] = []
    buf: list[str] = []
    depth = 0
    in_quotes = False
    for ch in expr:
        if ch == '"':
            in_quotes = not in_quotes
            buf.append(ch)
        elif not in_quotes:
            if ch == "(":
                depth += 1
                buf.append(ch)
            elif ch == ")":
                depth -= 1
                buf.append(ch)
            elif ch == "," and depth == 0:
                args.append("".join(buf).strip())
                buf = []
            else:
                buf.append(ch)
        else:
            buf.append(ch)
    if buf:
        args.append("".join(buf).strip())
    return args


def evaluate_excel_workbook(xlsx_bytes: bytes, sheet_name: str = "Holt-Winters") -> dict[str, object]:
    """Evaluasi seluruh rumus Excel di workbook (termasuk referensi lintas-sheet) secara deterministik."""
    wb = openpyxl.load_workbook(BytesIO(xlsx_bytes), data_only=False)
    cache: dict[tuple[str, str], object] = {}

    cross_ref_re = re.compile(r"'([^']+)'!\$?([A-Z]+)\$?(\d+)")
    col_ref_re = re.compile(r"\$?([A-Z]+)\$?(\d+)")

    def eval_cell(coord: str, s_name: str = sheet_name) -> object:
        coord = coord.replace("$", "")
        key = (s_name, coord)
        if key in cache:
            return cache[key]
        raw = wb[s_name][coord].value
        if not isinstance(raw, str) or not raw.startswith("="):
            cache[key] = raw
            return raw
        val = eval_formula(raw[1:], s_name)
        cache[key] = val
        return val

    def expand_range(rng_str: str, s_name: str) -> list[float]:
        start_s, end_s = rng_str.replace("$", "").split(":")
        m1 = re.fullmatch(r"([A-Z]+)(\d+)", start_s)
        m2 = re.fullmatch(r"([A-Z]+)(\d+)", end_s)
        assert m1 and m2
        c1 = openpyxl.utils.column_index_from_string(m1.group(1))
        r1 = int(m1.group(2))
        c2 = openpyxl.utils.column_index_from_string(m2.group(1))
        r2 = int(m2.group(2))
        vals: list[float] = []
        for r in range(r1, r2 + 1):
            for c in range(c1, c2 + 1):
                col_let = openpyxl.utils.get_column_letter(c)
                v = eval_cell(f"{col_let}{r}", s_name)
                if isinstance(v, (int, float)):
                    vals.append(float(v))
        return vals

    def replace_func_calls(expr: str, s_name: str) -> str:
        func_pattern = re.compile(r"\b(SUM|AVERAGE|ABS|MOD|INDEX|IF)\(")
        while True:
            match = None
            for m in func_pattern.finditer(expr):
                match = m
            if match is None:
                break
            fname = match.group(1)
            start_idx = match.end()
            depth = 1
            in_q = False
            i = start_idx
            while i < len(expr) and depth > 0:
                ch = expr[i]
                if ch == '"':
                    in_q = not in_q
                elif not in_q:
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                i += 1
            inner = expr[start_idx : i - 1]
            args = _split_top_level_args(inner)

            if fname == "SUM":
                total = sum(expand_range(args[0], s_name))
                rep = repr(float(total))
            elif fname == "AVERAGE":
                vals = expand_range(args[0], s_name)
                rep = repr(float(sum(vals) / len(vals)))
            elif fname == "ABS":
                rep = repr(abs(float(eval_formula(args[0], s_name))))
            elif fname == "MOD":
                a_v = float(eval_formula(args[0], s_name))
                b_v = float(eval_formula(args[1], s_name))
                rep = repr(float(a_v % b_v))
            elif fname == "INDEX":
                vals = expand_range(args[0], s_name)
                idx_1 = int(round(float(eval_formula(args[1], s_name))))
                rep = repr(float(vals[idx_1 - 1]))
            elif fname == "IF":
                cond_val = bool(eval_formula(args[0], s_name))
                chosen = args[1] if cond_val else args[2]
                res_v = eval_formula(chosen, s_name)
                rep = repr(res_v)
            else:
                raise ValueError(f"Fungsi tidak dikenal: {fname}")

            expr = expr[: match.start()] + rep + expr[i:]
        return expr

    def eval_formula(expr: str, s_name: str) -> object:
        s = expr.strip()
        if s.startswith('"') and s.endswith('"') and '"' not in s[1:-1]:
            return s[1:-1]
        s = replace_func_calls(s, s_name)

        parts = re.split(r'("[^"]*")', s)
        for idx in range(0, len(parts), 2):
            parts[idx] = cross_ref_re.sub(
                lambda m: f"({repr(eval_cell(f'{m.group(2)}{m.group(3)}', m.group(1)))})",
                parts[idx],
            )
            parts[idx] = col_ref_re.sub(
                lambda m: f"({repr(eval_cell(f'{m.group(1)}{m.group(2)}', s_name))})",
                parts[idx],
            )
            parts[idx] = parts[idx].replace("^", "**")
            parts[idx] = re.sub(r"(?<![<>!=])=(?!=)", "==", parts[idx])
        py_expr = "".join(parts)
        return eval(py_expr, {"__builtins__": {}}, {})

    ws = wb[sheet_name]
    for row in range(2, ws.max_row + 1):
        for col in range(1, ws.max_column + 1):
            coord = f"{openpyxl.utils.get_column_letter(col)}{row}"
            if ws[coord].value is not None:
                eval_cell(coord, sheet_name)

    return {coord: val for (sn, coord), val in cache.items() if sn == sheet_name}


def test_golden_1_additive_gorontalo() -> None:
    """Uji emas 1: Aditif L=12, latih 48, uji 12, alpha=0.72, beta=0.01, gamma=0.99."""
    _, y = load_gorontalo()
    ev = evaluate_model(
        y_all=y,
        n_train=48,
        alpha=0.72,
        beta=0.01,
        gamma=0.99,
        season_length=12,
        model_type="additive",
    )

    # Inisialisasi L=12
    assert ev.train_result.init.a_init == pytest.approx(20002.0, abs=1e-6)
    assert ev.train_result.init.t_init == pytest.approx(333.2431, abs=1e-4)
    assert ev.train_result.init.s_init[0] == pytest.approx(-4360.0, abs=1e-6)
    assert ev.train_result.init.s_init[11] == pytest.approx(4866.0, abs=1e-6)

    # Baris Januari 2016 (t=13 -> indeks 12)
    idx_13 = 12
    assert y[idx_13] == 22022.0
    assert ev.train_result.forecast[idx_13] == pytest.approx(15975.2431, abs=1e-4)
    assert ev.train_result.level[idx_13] == pytest.approx(24688.9081, abs=1e-4)
    assert ev.train_result.trend[idx_13] == pytest.approx(376.7797, abs=1e-4)
    assert ev.train_result.seasonal[idx_13] == pytest.approx(-2683.8390, abs=1e-4)
    assert ev.train_result.error[idx_13] == pytest.approx(6046.7569, abs=1e-4)

    # Metrik data latih
    assert ev.train_metrics.mse == pytest.approx(8277718.30, abs=0.01)
    assert ev.train_metrics.mape == pytest.approx(8.988, abs=0.001)

    # Ramalan uji bulan pertama (Jan 2019) & metrik uji
    assert ev.test_forecast[0] == pytest.approx(19103.41, abs=0.01)
    assert ev.test_metrics is not None
    assert ev.test_metrics.mse == pytest.approx(4208605.32, abs=0.01)
    assert ev.test_metrics.rmse == pytest.approx(2051.49, abs=0.01)
    assert ev.test_metrics.mae == pytest.approx(1543.40, abs=0.01)
    assert ev.test_metrics.mape == pytest.approx(7.460, abs=0.001)
    assert ev.test_metrics.lewis == "Sangat baik"

    # Latih ulang seluruh 60 bulan -> ramalan Jan 2020 = 16.981 dan Feb 2020 = 15.517
    full_res = run_additive(y, 0.72, 0.01, 0.99, season_length=12)
    fc_2020 = forecast_m(full_res.level[-1], full_res.trend[-1], full_res.seasonal[-12:], horizon=2, model_type="additive", season_length=12)
    assert round(fc_2020[0]) == 16981
    assert round(fc_2020[1]) == 15517


def test_golden_2_grid_search_and_naive() -> None:
    """Uji emas 2: Grid search 0.01 pada Aditif & Multiplikatif serta Naif Musiman."""
    _, y = load_gorontalo()
    y_train, y_test = y[:48], y[48:]

    gs_add = grid_search_vectorized(
        y_train=y_train,
        y_test=y_test,
        season_length=12,
        model_type="additive",
        step=0.01,
        top_n=10,
    )
    assert gs_add.total_combinations == 99 ** 3
    assert gs_add.best_alpha == pytest.approx(0.72, abs=1e-6)
    assert gs_add.best_beta == pytest.approx(0.01, abs=1e-6)
    assert gs_add.best_gamma == pytest.approx(0.99, abs=1e-6)
    assert gs_add.best_mse_train == pytest.approx(8277718.30, abs=1.0)
    assert gs_add.best_mape_test == pytest.approx(7.46, abs=0.01)

    gs_mul = grid_search_vectorized(
        y_train=y_train,
        y_test=y_test,
        season_length=12,
        model_type="multiplicative",
        step=0.01,
        top_n=10,
    )
    assert gs_mul.best_alpha == pytest.approx(0.66, abs=1e-6)
    assert gs_mul.best_beta == pytest.approx(0.01, abs=1e-6)
    assert gs_mul.best_gamma == pytest.approx(0.99, abs=1e-6)
    assert gs_mul.best_mse_train == pytest.approx(10465803.0, abs=5.0)
    assert gs_mul.best_mape_test == pytest.approx(8.83, abs=0.02)

    naive_fc = naive_seasonal(y, n_train=48, season_length=12)
    naive_m = metrics(y_test, naive_fc)
    assert naive_m.mape == pytest.approx(33.8, abs=0.5)


@pytest.mark.parametrize("model_type", ["additive", "multiplicative"])
def test_excel_export_formulas_match_python(model_type: str) -> None:
    """Pastikan file Excel ekspor memakai rumus hidup dan hasilnya identik dengan Python."""
    dates, y = load_gorontalo()
    alpha, beta, gamma = (0.72, 0.01, 0.99) if model_type == "additive" else (0.66, 0.01, 0.99)

    ev = evaluate_model(
        y_all=y,
        n_train=48,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        season_length=12,
        model_type=model_type,  # type: ignore[arg-type]
    )

    xlsx_bytes = create_holt_winters_excel(
        dates=dates,
        y_all=y,
        n_train=48,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        season_length=12,
        model_type=model_type,  # type: ignore[arg-type]
    )

    wb = openpyxl.load_workbook(BytesIO(xlsx_bytes), data_only=False)
    ws = wb["Holt-Winters"]

    # Pastikan sel hitungan berisi rumus, bukan angka mati
    assert str(ws["F13"].value).startswith("=")
    assert str(ws["G13"].value).startswith("=")
    assert str(ws["F14"].value).startswith("=")
    assert str(ws["I14"].value).startswith("=")
    assert str(ws["I50"].value).startswith("=")
    assert str(ws["R7"].value).startswith("=")
    assert str(ws["R10"].value).startswith("=")
    assert str(ws["R11"].value).startswith("=")

    evaluated = evaluate_excel_workbook(xlsx_bytes)

    assert evaluated["R7"] == pytest.approx(ev.train_metrics.mse, rel=1e-9, abs=1e-6)
    assert evaluated["R8"] == pytest.approx(ev.train_metrics.mape, rel=1e-9, abs=1e-6)
    assert ev.test_metrics is not None
    assert evaluated["R9"] == pytest.approx(ev.test_metrics.mse, rel=1e-9, abs=1e-6)
    assert evaluated["R10"] == pytest.approx(ev.test_metrics.mape, rel=1e-9, abs=1e-6)
    assert evaluated["R11"] == ev.test_metrics.lewis

    # Periksa setiap baris latih dan uji
    for t in range(12, 48):
        r = t + 2
        assert evaluated[f"F{r}"] == pytest.approx(ev.train_result.level[t], rel=1e-9, abs=1e-6)
        assert evaluated[f"G{r}"] == pytest.approx(ev.train_result.trend[t], rel=1e-9, abs=1e-6)
        assert evaluated[f"H{r}"] == pytest.approx(ev.train_result.seasonal[t], rel=1e-9, abs=1e-6)
        assert evaluated[f"I{r}"] == pytest.approx(ev.train_result.forecast[t], rel=1e-9, abs=1e-6)
        assert evaluated[f"J{r}"] == pytest.approx(ev.train_result.error[t], rel=1e-9, abs=1e-6)

    for m_idx in range(12):
        r = 50 + m_idx
        assert evaluated[f"N{r}"] == m_idx + 1
        assert evaluated[f"I{r}"] == pytest.approx(ev.test_forecast[m_idx], rel=1e-9, abs=1e-6)
        assert evaluated[f"J{r}"] == pytest.approx(ev.test_error[m_idx], rel=1e-9, abs=1e-6)

    # Pastikan Sheet 2 'Ramalan ke Depan' ada, berumus hidup, dan sama persis dengan Python
    assert "Ramalan ke Depan" in wb.sheetnames
    evaluated_s2 = evaluate_excel_workbook(xlsx_bytes, sheet_name="Ramalan ke Depan")
    ev_full = evaluate_model(y, n_train=len(y), alpha=alpha, beta=beta, gamma=gamma, season_length=12, model_type=model_type)  # type: ignore[arg-type]
    fc_future = forecast_m(
        ev_full.train_result.level[-1],
        ev_full.train_result.trend[-1],
        ev_full.train_result.seasonal[-12:],
        horizon=12,
        model_type=model_type,  # type: ignore[arg-type]
        season_length=12,
    )
    for m_idx in range(12):
        assert evaluated_s2[f"I{62 + m_idx}"] == pytest.approx(fc_future[m_idx], rel=1e-9, abs=1e-6)
        assert evaluated_s2[f"N{16 + m_idx}"] == pytest.approx(fc_future[m_idx], rel=1e-9, abs=1e-6)

    # Pastikan CSV tabel perhitungan sama persis dengan Sheet 1 Excel
    csv_df = format_csv_calculation_table(build_calculation_table(dates, y, ev))
    for t in range(12, 48):
        r = t + 2
        assert csv_df.loc[t, "At (level)"] == pytest.approx(evaluated[f"F{r}"], rel=1e-9, abs=1e-6)
        assert csv_df.loc[t, "Forecast"] == pytest.approx(evaluated[f"I{r}"], rel=1e-9, abs=1e-6)
    for m_idx in range(12):
        idx_r = 48 + m_idx
        r = 50 + m_idx
        assert csv_df.loc[idx_r, "Forecast"] == pytest.approx(evaluated[f"I{r}"], rel=1e-9, abs=1e-6)
        assert int(csv_df.loc[idx_r, "m"]) == m_idx + 1

    # Pastikan Excel mandiri 'Ramalan ke Depan' sama persis dengan Python & Sheet 2
    fc_xlsx_bytes = create_forecast_excel(
        dates=dates,
        y_all=y,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        season_length=12,
        model_type=model_type,  # type: ignore[arg-type]
        horizon=12,
        mse_train=ev.train_metrics.mse,
        mape_train=ev.train_metrics.mape,
        mse_test=ev.test_metrics.mse,
        mape_test=ev.test_metrics.mape,
        lewis=ev.test_metrics.lewis,
    )
    eval_fc_standalone = evaluate_excel_workbook(fc_xlsx_bytes, sheet_name="Ramalan ke Depan")
    for m_idx in range(12):
        assert eval_fc_standalone[f"I{62 + m_idx}"] == pytest.approx(fc_future[m_idx], rel=1e-9, abs=1e-6)
        assert eval_fc_standalone[f"N{16 + m_idx}"] == pytest.approx(fc_future[m_idx], rel=1e-9, abs=1e-6)


def test_validation_and_edge_cases() -> None:
    """Uji validasi input (data pendek, nol pada multiplikatif, kriteria Lewis, forecast_m)."""
    with pytest.raises(ValueError, match="terlalu pendek"):
        init_components(np.arange(1, 20, dtype=float), season_length=12, model_type="additive")

    bad_y = np.ones(30, dtype=float)
    bad_y[5] = 0.0
    with pytest.raises(ValueError, match="multiplikatif"):
        run_multiplicative(bad_y, 0.3, 0.1, 0.5, season_length=12)

    assert lewis_criteria(9.99) == "Sangat baik"
    assert lewis_criteria(10.0) == "Baik"
    assert lewis_criteria(19.99) == "Baik"
    assert lewis_criteria(25.0) == "Cukup"
    assert lewis_criteria(50.0) == "Buruk"

    # Uji forecast_m langsung
    res = run_additive(np.arange(100, 148, dtype=float), 0.5, 0.2, 0.3, season_length=12)
    fc = forecast_m(res.level[-1], res.trend[-1], res.seasonal[-12:], horizon=6, model_type="additive", season_length=12)
    assert len(fc) == 6

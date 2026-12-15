"""Modul pembuat file Excel (.xlsx) berumus hidup untuk metode Holt-Winters.

Susunan kolom (A-O), panel parameter & hasil (Q-R), baris inisialisasi,
pemulusan data latih, dan ramalan data uji mengikuti template Excel tugas kuliah.
"""

from __future__ import annotations

from io import BytesIO
from typing import Sequence

import numpy as np
import openpyxl
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd

from core.holtwinters import ModelType, NAMA_BULAN_ID


def create_holt_winters_excel(
    dates: pd.Series | pd.DatetimeIndex | Sequence,
    y_all: Sequence[float] | np.ndarray,
    n_train: int,
    alpha: float,
    beta: float,
    gamma: float,
    season_length: int = 12,
    model_type: ModelType = "additive",
    value_label: str = "Nilai",
    source_note: str = "",
    horizon: int = 12,
) -> bytes:
    """Bangun workbook Excel berumus hidup (satu sheet 'Holt-Winters') dan kembalikan bytes."""
    dt = pd.to_datetime(dates)
    arr = np.asarray(y_all, dtype=np.float64)
    n_total = len(arr)
    L = int(season_length)
    n_test = n_total - n_train

    if n_total < 2 * L:
        raise ValueError(f"Jumlah data ({n_total}) minimal harus 2 x L ({2 * L}).")
    if not (2 * L <= n_train <= n_total):
        raise ValueError(f"n_train ({n_train}) harus berada di antara {2 * L} dan {n_total}.")
    if model_type not in ("additive", "multiplicative"):
        raise ValueError("Jenis model harus 'additive' atau 'multiplicative'.")

    is_add = model_type == "additive"

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Holt-Winters"
    ws.views.sheetView[0].showGridLines = True

    # Gaya warna dan font bernuansa pink lembut (selaras dengan dashboard)
    thin_side = Side(style="thin", color="F3D4E2")
    border_cell = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    fill_header = PatternFill("solid", fgColor="DB2777")
    fill_panel_hdr = PatternFill("solid", fgColor="BE185D")
    fill_init = PatternFill("solid", fgColor="FDF2F8")
    fill_train = PatternFill("solid", fgColor="FFFFFF")
    fill_test = PatternFill("solid", fgColor="FBCFE8")
    fill_param = PatternFill("solid", fgColor="FCE7F3")
    fill_note = PatternFill("solid", fgColor="FFF8FB")

    font_header = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    font_regular = Font(name="Calibri", size=10, color="1F2937")
    font_bold = Font(name="Calibri", size=10, bold=True, color="1F2937")
    font_note = Font(name="Calibri", size=9, color="4B5563")

    align_center = Alignment(horizontal="center", vertical="center", wrap_text=True)
    align_left = Alignment(horizontal="left", vertical="center", wrap_text=True)
    align_right = Alignment(horizontal="right", vertical="center")

    init_end_row = L + 1
    train_start_row = L + 2
    train_end_row = n_train + 1
    test_start_row = n_train + 2
    last_row = n_total + 1

    # Header kolom A..O
    if is_add:
        f_hdr = "At (level)\n=α*(Yt-St-L)+(1-α)*(At-1+Tt-1)"
        h_hdr = "St (musiman)\n=γ*(Yt-At)+(1-γ)*St-L"
        i_hdr = "Forecast\n=(At-1+Tt-1)+St-L"
    else:
        f_hdr = "At (level)\n=α*(Yt/St-L)+(1-α)*(At-1+Tt-1)"
        h_hdr = "St (musiman)\n=γ*(Yt/At)+(1-γ)*St-L"
        i_hdr = "Forecast\n=(At-1+Tt-1)*St-L"

    headers = {
        1: "Tahun",
        2: "Bulan",
        3: f"{value_label} (Y)\nketik data",
        4: "Periode\nurut 1,2,3...",
        5: f"Y(L+t) - Y(t)\n=C{L+2}-C2",
        6: f_hdr,
        7: "Tt (tren)\n=β*(At-At-1)+(1-β)*Tt-1",
        8: h_hdr,
        9: i_hdr,
        10: "Error (Y-F)\n=C-I",
        11: "ABS Error\n=ABS(J)",
        12: "Error^2\n=J^2",
        13: "APE (%)\n=ABS(J/C)*100",
        14: f"m\n=D-D{train_end_row}",
        15: "Keterangan",
    }

    ws.row_dimensions[1].height = 36
    for col_idx, text in headers.items():
        cell = ws.cell(row=1, column=col_idx, value=text)
        cell.font = font_header
        cell.fill = fill_header
        cell.alignment = align_center
        cell.border = border_cell

    # Isi baris data (baris 2 .. n_total + 1)
    y_num_fmt = "#,##0" if np.all(np.mod(arr, 1) == 0) else "#,##0.00"
    prev_year = None
    for idx in range(n_total):
        r = idx + 2
        ws.row_dimensions[r].height = 19
        d = dt[idx]
        yr = int(d.year)
        yr_cell_val = yr if yr != prev_year else None
        prev_year = yr
        month_name = NAMA_BULAN_ID[int(d.month) - 1]
        y_val = float(arr[idx])
        period = idx + 1

        ws.cell(row=r, column=1, value=yr_cell_val).alignment = align_center
        ws.cell(row=r, column=2, value=month_name).alignment = align_center
        c_cell = ws.cell(row=r, column=3, value=y_val)
        c_cell.number_format = y_num_fmt
        c_cell.alignment = align_right
        d_cell = ws.cell(row=r, column=4, value=period)
        d_cell.alignment = align_center

        if idx < L:
            row_fill = fill_init
            ws.cell(row=r, column=5, value=f"=C{r + L}-C{r}").number_format = "#,##0"
            if idx == L - 1:
                f_cell = ws.cell(row=r, column=6, value=f"=SUM(C2:C{init_end_row})/$R$2")
                f_cell.number_format = "#,##0.0000"
                g_cell = ws.cell(row=r, column=7, value=f"=SUM(E2:E{init_end_row})/($R$2^2)")
                g_cell.number_format = "#,##0.0000"

            h_formula = f"=C{r}-$F${init_end_row}" if is_add else f"=C{r}/$F${init_end_row}"
            h_cell = ws.cell(row=r, column=8, value=h_formula)
            h_cell.number_format = "#,##0.0000" if is_add else "0.0000"
            ws.cell(row=r, column=15, value="Inisialisasi (musim ke-1)")

        elif idx < n_train:
            row_fill = fill_train
            if is_add:
                f_formula = f"=$R$3*(C{r}-H{r - L})+(1-$R$3)*(F{r - 1}+G{r - 1})"
                h_formula = f"=$R$5*(C{r}-F{r})+(1-$R$5)*H{r - L}"
                i_formula = f"=(F{r - 1}+G{r - 1})+H{r - L}"
            else:
                f_formula = f"=$R$3*(C{r}/H{r - L})+(1-$R$3)*(F{r - 1}+G{r - 1})"
                h_formula = f"=$R$5*(C{r}/F{r})+(1-$R$5)*H{r - L}"
                i_formula = f"=(F{r - 1}+G{r - 1})*H{r - L}"

            g_formula = f"=$R$4*(F{r}-F{r - 1})+(1-$R$4)*G{r - 1}"

            ws.cell(row=r, column=6, value=f_formula).number_format = "#,##0.0000"
            ws.cell(row=r, column=7, value=g_formula).number_format = "#,##0.0000"
            ws.cell(row=r, column=8, value=h_formula).number_format = "#,##0.0000" if is_add else "0.0000"
            ws.cell(row=r, column=9, value=i_formula).number_format = "#,##0.00"
            ws.cell(row=r, column=10, value=f"=C{r}-I{r}").number_format = "#,##0.00"
            ws.cell(row=r, column=11, value=f"=ABS(J{r})").number_format = "#,##0.00"
            ws.cell(row=r, column=12, value=f"=J{r}^2").number_format = "#,##0.00"
            ws.cell(row=r, column=13, value=f'=IF(C{r}=0,"",ABS(J{r}/C{r})*100)').number_format = "0.000"
            ws.cell(row=r, column=15, value="Pemulusan (data latih)")

        else:
            row_fill = fill_test
            ws.cell(row=r, column=14, value=f"=D{r}-$D${train_end_row}").alignment = align_center
            s_start = train_end_row - L + 1
            op = "+" if is_add else "*"
            i_formula = (
                f"=($F${train_end_row}+$G${train_end_row}*N{r})"
                f"{op}INDEX($H${s_start}:$H${train_end_row},MOD(N{r}-1,$R$2)+1)"
            )
            ws.cell(row=r, column=9, value=i_formula).number_format = "#,##0.00"
            ws.cell(row=r, column=10, value=f"=C{r}-I{r}").number_format = "#,##0.00"
            ws.cell(row=r, column=11, value=f"=ABS(J{r})").number_format = "#,##0.00"
            ws.cell(row=r, column=12, value=f"=J{r}^2").number_format = "#,##0.00"
            ws.cell(row=r, column=13, value=f'=IF(C{r}=0,"",ABS(J{r}/C{r})*100)').number_format = "0.000"
            ws.cell(row=r, column=15, value="Ramalan (data uji)")

        for col_idx in range(1, 16):
            cell = ws.cell(row=r, column=col_idx)
            cell.font = font_regular
            cell.fill = row_fill
            cell.border = border_cell

    # Panel Parameter & Hasil di kolom Q-R
    ws.cell(row=1, column=17, value="PARAMETER & HASIL").font = font_header
    ws.cell(row=1, column=17).fill = fill_panel_hdr
    ws.cell(row=1, column=17).alignment = align_left
    ws.cell(row=1, column=18, value="Nilai").font = font_header
    ws.cell(row=1, column=18).fill = fill_panel_hdr
    ws.cell(row=1, column=18).alignment = align_center

    panel_rows = [
        (2, "L (panjang musim, tetap)", int(L), "0", fill_note),
        (3, "Alpha (α) - level", float(alpha), "0.00", fill_param),
        (4, "Beta (β) - tren", float(beta), "0.00", fill_param),
        (5, "Gamma (γ) - musiman", float(gamma), "0.00", fill_param),
        (6, "Jenis Model", "Aditif" if is_add else "Multiplikatif", "@", fill_note),
        (7, f"MSE data latih (periode {L + 1}-{n_train})", f"=AVERAGE(L{train_start_row}:L{train_end_row})", "#,##0.00", fill_note),
        (8, "MAPE data latih (%)", f"=AVERAGE(M{train_start_row}:M{train_end_row})", "0.000", fill_note),
    ]

    if n_test > 0:
        panel_rows.extend(
            [
                (9, f"MSE data uji ({n_test} periode)", f"=AVERAGE(L{test_start_row}:L{last_row})", "#,##0.00", fill_note),
                (10, "MAPE data uji (%)", f"=AVERAGE(M{test_start_row}:M{last_row})", "0.000", fill_note),
                (11, "Kriteria MAPE uji (Lewis)", '=IF(R10<10,"Sangat baik",IF(R10<20,"Baik",IF(R10<50,"Cukup","Buruk")))', "@", fill_note),
            ]
        )
    else:
        panel_rows.extend(
            [
                (9, "MSE data uji", "-", "@", fill_note),
                (10, "MAPE data uji (%)", "-", "@", fill_note),
                (11, "Kriteria MAPE latih (Lewis)", '=IF(R8<10,"Sangat baik",IF(R8<20,"Baik",IF(R8<50,"Cukup","Buruk")))', "@", fill_note),
            ]
        )

    for r_idx, label, val, num_fmt, bg_fill in panel_rows:
        q_cell = ws.cell(row=r_idx, column=17, value=label)
        q_cell.font = font_bold if r_idx in (3, 4, 5, 7, 8, 9, 10, 11) else font_regular
        q_cell.fill = bg_fill
        q_cell.alignment = align_left
        q_cell.border = border_cell

        r_cell = ws.cell(row=r_idx, column=18, value=val)
        r_cell.font = font_bold if r_idx in (3, 4, 5, 7, 8, 9, 10, 11) else font_regular
        r_cell.fill = bg_fill
        r_cell.number_format = num_fmt
        r_cell.alignment = align_right if not isinstance(val, str) or val.startswith("=") else align_center
        r_cell.border = border_cell

    # Dokumentasi rumus tiap kolom di Q13..Q26
    r0 = train_start_row
    model_label_lower = "aditif" if is_add else "multiplikatif"
    notes = [
        (13, f"RUMUS TIAP KOLOM (contoh baris {r0}, {model_label_lower})"),
        (14, f"E  Selisih       =C{r0}-C2  (dipakai untuk tren awal, baris 2-{init_end_row})"),
        (15, f"F  Level (At)    {'=$R$3*(C'+str(r0)+'-H2)+(1-$R$3)*(F'+str(init_end_row)+'+G'+str(init_end_row)+')' if is_add else '=$R$3*(C'+str(r0)+'/H2)+(1-$R$3)*(F'+str(init_end_row)+'+G'+str(init_end_row)+')'}"),
        (16, f"G  Tren (Tt)     =$R$4*(F{r0}-F{init_end_row})+(1-$R$4)*G{init_end_row}"),
        (17, f"H  Musiman (St)  {'=$R$5*(C'+str(r0)+'-F'+str(r0)+')+(1-$R$5)*H2' if is_add else '=$R$5*(C'+str(r0)+'/F'+str(r0)+')+(1-$R$5)*H2'}"),
        (18, f"I  Forecast      {'=(F'+str(init_end_row)+'+G'+str(init_end_row)+')+H2' if is_add else '=(F'+str(init_end_row)+'+G'+str(init_end_row)+')*H2'}"),
        (19, f"J  Error         =C{r0}-I{r0}"),
        (20, f"K  ABS Error     =ABS(J{r0})"),
        (21, f"L  Error^2       =J{r0}^2"),
        (22, f"M  APE (%)       =ABS(J{r0}/C{r0})*100"),
        (23, f"N  m             =D{test_start_row if n_test > 0 else train_end_row}-$D${train_end_row}"),
        (24, f"Awal: F{init_end_row}=SUM(C2:C{init_end_row})/$R$2 ; G{init_end_row}=SUM(E2:E{init_end_row})/($R$2^2)"),
        (25, f"MSE = AVERAGE(L{r0}:L{train_end_row}) ; MAPE = AVERAGE(M{r0}:M{train_end_row})"),
    ]
    if n_test > 0:
        notes.append((26, f"Baris {test_start_row}-{last_row} (pink lembut): ramalan uji dari A, T, S periode {n_train}"))

    for r_idx, text in notes:
        c = ws.cell(row=r_idx, column=17, value=text)
        c.font = font_bold if r_idx == 13 else font_note
        c.alignment = Alignment(horizontal="left", vertical="center")

    # Grafik Aktual vs Forecast (warna abu gelap & pink)
    chart = LineChart()
    chart.title = f"Aktual vs Ramalan Holt-Winters ({'Aditif' if is_add else 'Multiplikatif'})"
    chart.y_axis.title = value_label
    chart.x_axis.title = "Periode"
    chart.style = 2
    chart.width = 17
    chart.height = 9.5

    data_y = Reference(ws, min_col=3, min_row=1, max_row=last_row)
    data_f = Reference(ws, min_col=9, min_row=1, max_row=last_row)
    cats = Reference(ws, min_col=4, min_row=2, max_row=last_row)
    chart.add_data(data_y, titles_from_data=True)
    chart.add_data(data_f, titles_from_data=True)
    chart.set_categories(cats)
    if len(chart.series) >= 2:
        chart.series[0].graphicalProperties.line.solidFill = "4B4549"
        chart.series[0].graphicalProperties.line.width = 24000
        chart.series[1].graphicalProperties.line.solidFill = "DB2777"
        chart.series[1].graphicalProperties.line.width = 24000
        chart.series[1].graphicalProperties.line.dashStyle = "dash"
    ws.add_chart(chart, "Q28")

    if source_note:
        src_cell = ws.cell(row=49, column=17, value=f"Sumber data: {source_note}")
        src_cell.font = font_note
        src_cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

    # Lebar kolom rapi
    col_widths = {
        1: 8,
        2: 8,
        3: 20,
        4: 11,
        5: 15,
        6: 18,
        7: 15,
        8: 17,
        9: 17,
        10: 14,
        11: 14,
        12: 16,
        13: 12,
        14: 10,
        15: 25,
        16: 3,
        17: 56,
        18: 18,
    }
    for col_idx, width in col_widths.items():
        ws.column_dimensions[get_column_letter(col_idx)].width = width

    ws.freeze_panes = "A2"

    # Sheet 2: Ramalan ke Depan (latih ulang seluruh data dengan rumus hidup)
    if horizon > 0:
        ws2 = wb.create_sheet(title="Ramalan ke Depan")
        ws2.views.sheetView[0].showGridLines = True
        ws2.row_dimensions[1].height = 32

        s2_headers = {
            1: "Tahun",
            2: "Bulan",
            3: f"{value_label} (Y)",
            4: "Periode",
            5: "Y(L+t) - Y(t)",
            6: "At (level)",
            7: "Tt (tren)",
            8: "St (musiman)",
            9: "Forecast / Ramalan",
            10: "m",
            11: "Keterangan",
        }
        for col_idx, text in s2_headers.items():
            cell = ws2.cell(row=1, column=col_idx, value=text)
            cell.font = font_header
            cell.fill = fill_header
            cell.alignment = align_center
            cell.border = border_cell

        ref_L = "'Holt-Winters'!$R$2"
        ref_a = "'Holt-Winters'!$R$3"
        ref_b = "'Holt-Winters'!$R$4"
        ref_g = "'Holt-Winters'!$R$5"
        full_end_row = n_total + 1

        prev_yr2 = None
        for idx in range(n_total):
            r = idx + 2
            ws2.row_dimensions[r].height = 19
            d = dt[idx]
            yr = int(d.year)
            yr_val = yr if yr != prev_yr2 else None
            prev_yr2 = yr

            ws2.cell(row=r, column=1, value=yr_val).alignment = align_center
            ws2.cell(row=r, column=2, value=NAMA_BULAN_ID[int(d.month) - 1]).alignment = align_center
            c_c = ws2.cell(row=r, column=3, value=f"='Holt-Winters'!C{r}")
            c_c.number_format = y_num_fmt
            c_c.alignment = align_right
            ws2.cell(row=r, column=4, value=idx + 1).alignment = align_center

            if idx < L:
                r_fill = fill_init
                ws2.cell(row=r, column=5, value=f"=C{r + L}-C{r}").number_format = y_num_fmt
                if idx == L - 1:
                    ws2.cell(row=r, column=6, value=f"=SUM(C2:C{init_end_row})/{ref_L}").number_format = "#,##0.0000"
                    ws2.cell(row=r, column=7, value=f"=SUM(E2:E{init_end_row})/({ref_L}^2)").number_format = "#,##0.0000"
                h_f = f"=C{r}-$F${init_end_row}" if is_add else f"=C{r}/$F${init_end_row}"
                ws2.cell(row=r, column=8, value=h_f).number_format = "#,##0.0000" if is_add else "0.0000"
                ws2.cell(row=r, column=11, value="Inisialisasi (musim ke-1)")
            else:
                r_fill = fill_train
                if is_add:
                    f_f = f"={ref_a}*(C{r}-H{r - L})+(1-{ref_a})*(F{r - 1}+G{r - 1})"
                    h_f = f"={ref_g}*(C{r}-F{r})+(1-{ref_g})*H{r - L}"
                    i_f = f"=(F{r - 1}+G{r - 1})+H{r - L}"
                else:
                    f_f = f"={ref_a}*(C{r}/H{r - L})+(1-{ref_a})*(F{r - 1}+G{r - 1})"
                    h_f = f"={ref_g}*(C{r}/F{r})+(1-{ref_g})*H{r - L}"
                    i_f = f"=(F{r - 1}+G{r - 1})*H{r - L}"
                g_f = f"={ref_b}*(F{r}-F{r - 1})+(1-{ref_b})*G{r - 1}"
                ws2.cell(row=r, column=6, value=f_f).number_format = "#,##0.0000"
                ws2.cell(row=r, column=7, value=g_f).number_format = "#,##0.0000"
                ws2.cell(row=r, column=8, value=h_f).number_format = "#,##0.0000" if is_add else "0.0000"
                ws2.cell(row=r, column=9, value=i_f).number_format = "#,##0.00"
                ws2.cell(row=r, column=11, value="Pemulusan (seluruh data)")

            for c_i in range(1, 12):
                cell = ws2.cell(row=r, column=c_i)
                cell.font = font_regular
                cell.fill = r_fill
                cell.border = border_cell

        last_dt = pd.Timestamp(dt.iloc[-1] if isinstance(dt, pd.Series) else dt[-1])
        future_dates = pd.date_range(start=last_dt + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
        s_full_start = full_end_row - L + 1
        op_f = "+" if is_add else "*"

        for m_idx, f_dt in enumerate(future_dates, start=1):
            r = full_end_row + m_idx
            ws2.row_dimensions[r].height = 19
            yr = int(f_dt.year)
            yr_val = yr if yr != prev_yr2 else None
            prev_yr2 = yr

            ws2.cell(row=r, column=1, value=yr_val).alignment = align_center
            ws2.cell(row=r, column=2, value=NAMA_BULAN_ID[int(f_dt.month) - 1]).alignment = align_center
            ws2.cell(row=r, column=4, value=n_total + m_idx).alignment = align_center
            ws2.cell(row=r, column=10, value=f"=D{r}-$D${full_end_row}").alignment = align_center
            i_future = (
                f"=($F${full_end_row}+$G${full_end_row}*J{r})"
                f"{op_f}INDEX($H${s_full_start}:$H${full_end_row},MOD(J{r}-1,{ref_L})+1)"
            )
            ws2.cell(row=r, column=9, value=i_future).number_format = "#,##0.00"
            ws2.cell(row=r, column=11, value="Ramalan ke depan")

            for c_i in range(1, 12):
                cell = ws2.cell(row=r, column=c_i)
                cell.font = font_bold if c_i == 9 else font_regular
                cell.fill = fill_test
                cell.border = border_cell

        # Panel Ringkasan & Tabel Ramalan di kolom M-N
        ws2.cell(row=1, column=13, value="RINGKASAN RAMALAN").font = font_header
        ws2.cell(row=1, column=13).fill = fill_panel_hdr
        ws2.cell(row=1, column=13).alignment = align_left
        ws2.cell(row=1, column=14, value="Nilai").font = font_header
        ws2.cell(row=1, column=14).fill = fill_panel_hdr
        ws2.cell(row=1, column=14).alignment = align_center

        s2_summary = [
            (2, "Model", "='Holt-Winters'!R6", "@"),
            (3, "Alpha (α)", f"={ref_a}", "0.00"),
            (4, "Beta (β)", f"={ref_b}", "0.00"),
            (5, "Gamma (γ)", f"={ref_g}", "0.00"),
            (6, "Panjang musim (L)", f"={ref_L}", "0"),
            (7, "MSE latih", "='Holt-Winters'!R7", "#,##0.00"),
            (8, "RMSE latih", "='Holt-Winters'!R7^0.5", "#,##0.00"),
            (9, "MAPE latih (%)", "='Holt-Winters'!R8", "0.000"),
            (10, "MSE uji", "='Holt-Winters'!R9", "#,##0.00" if n_test > 0 else "@"),
            (11, "RMSE uji", "='Holt-Winters'!R9^0.5" if n_test > 0 else "-", "#,##0.00" if n_test > 0 else "@"),
            (12, "MAPE uji (%)", "='Holt-Winters'!R10", "0.000" if n_test > 0 else "@"),
            (13, "Kriteria Lewis", "='Holt-Winters'!R11", "@"),
        ]
        for r_idx, lbl_s, val_s, fmt_s in s2_summary:
            mc = ws2.cell(row=r_idx, column=13, value=lbl_s)
            mc.font = font_regular
            mc.fill = fill_note
            mc.border = border_cell
            nc = ws2.cell(row=r_idx, column=14, value=val_s)
            nc.font = font_bold
            nc.fill = fill_note
            nc.number_format = fmt_s
            nc.alignment = align_right if fmt_s != "@" else align_center
            nc.border = border_cell

        ws2.cell(row=15, column=13, value=f"Ramalan {horizon} Bulan ke Depan").font = font_header
        ws2.cell(row=15, column=13).fill = fill_panel_hdr
        ws2.cell(row=15, column=14, value="Ramalan").font = font_header
        ws2.cell(row=15, column=14).fill = fill_panel_hdr
        ws2.cell(row=15, column=14).alignment = align_center

        for m_idx, f_dt in enumerate(future_dates, start=1):
            rr = 15 + m_idx
            src_r = full_end_row + m_idx
            lbl_dt = f"{NAMA_BULAN_ID[int(f_dt.month) - 1]} {int(f_dt.year)}"
            c_m = ws2.cell(row=rr, column=13, value=lbl_dt)
            c_m.font = font_regular
            c_m.fill = fill_param
            c_m.border = border_cell
            c_v = ws2.cell(row=rr, column=14, value=f"=I{src_r}")
            c_v.font = font_bold
            c_v.fill = fill_param
            c_v.number_format = "#,##0.00"
            c_v.alignment = align_right
            c_v.border = border_cell

        s2_widths = {1: 8, 2: 8, 3: 18, 4: 10, 5: 14, 6: 16, 7: 14, 8: 16, 9: 18, 10: 8, 11: 24, 12: 3, 13: 28, 14: 16}
        for c_i, w in s2_widths.items():
            ws2.column_dimensions[get_column_letter(c_i)].width = w

        chart2 = LineChart()
        chart2.title = f"Aktual & Ramalan {horizon} Bulan ke Depan ({'Aditif' if is_add else 'Multiplikatif'})"
        chart2.y_axis.title = value_label
        chart2.x_axis.title = "Periode"
        chart2.style = 2
        chart2.width = 16
        chart2.height = 9
        s2_last = full_end_row + horizon
        chart2.add_data(Reference(ws2, min_col=3, min_row=1, max_row=s2_last), titles_from_data=True)
        chart2.add_data(Reference(ws2, min_col=9, min_row=1, max_row=s2_last), titles_from_data=True)
        chart2.set_categories(Reference(ws2, min_col=4, min_row=2, max_row=s2_last))
        if len(chart2.series) >= 2:
            chart2.series[0].graphicalProperties.line.solidFill = "4B4549"
            chart2.series[0].graphicalProperties.line.width = 24000
            chart2.series[1].graphicalProperties.line.solidFill = "DB2777"
            chart2.series[1].graphicalProperties.line.width = 24000
            chart2.series[1].graphicalProperties.line.dashStyle = "dash"
        ws2.add_chart(chart2, f"M{17 + horizon}")
        ws2.freeze_panes = "A2"

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


def create_forecast_excel(
    dates: pd.Series | pd.DatetimeIndex | Sequence,
    y_all: Sequence[float] | np.ndarray,
    alpha: float,
    beta: float,
    gamma: float,
    season_length: int = 12,
    model_type: ModelType = "additive",
    value_label: str = "Nilai",
    horizon: int = 12,
    mse_train: float | None = None,
    mape_train: float | None = None,
    mse_test: float | None = None,
    mape_test: float | None = None,
    lewis: str = "-",
) -> bytes:
    """Bangun workbook Excel mandiri 1 sheet 'Ramalan ke Depan' berwarna pink seperti Sheet 2."""
    dt = pd.to_datetime(dates)
    arr = np.asarray(y_all, dtype=np.float64)
    n_total = len(arr)
    L = int(season_length)
    is_add = model_type == "additive"

    if n_total < 2 * L:
        raise ValueError(f"Jumlah data ({n_total}) minimal harus 2 x L ({2 * L}).")

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Ramalan ke Depan"
    ws.views.sheetView[0].showGridLines = True
    ws.row_dimensions[1].height = 32

    thin_side = Side(style="thin", color="F3D4E2")
    border_cell = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    fill_header = PatternFill("solid", fgColor="DB2777")
    fill_panel_hdr = PatternFill("solid", fgColor="BE185D")
    fill_init = PatternFill("solid", fgColor="FDF2F8")
    fill_train = PatternFill("solid", fgColor="FFFFFF")
    fill_test = PatternFill("solid", fgColor="FBCFE8")
    fill_param = PatternFill("solid", fgColor="FCE7F3")
    fill_note = PatternFill("solid", fgColor="FFF8FB")

    font_header = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    font_regular = Font(name="Calibri", size=10, color="1F2937")
    font_bold = Font(name="Calibri", size=10, bold=True, color="1F2937")

    align_center = Alignment(horizontal="center", vertical="center", wrap_text=True)
    align_right = Alignment(horizontal="right", vertical="center")

    headers = {
        1: "Tahun",
        2: "Bulan",
        3: f"{value_label} (Y)",
        4: "Periode",
        5: "Y(L+t) - Y(t)",
        6: "At (level)",
        7: "Tt (tren)",
        8: "St (musiman)",
        9: "Forecast / Ramalan",
        10: "m",
        11: "Keterangan",
    }
    for col_idx, text in headers.items():
        cell = ws.cell(row=1, column=col_idx, value=text)
        cell.font = font_header
        cell.fill = fill_header
        cell.alignment = align_center
        cell.border = border_cell

    # Panel Ringkasan & Parameter Mandiri di kolom M-N (sel parameter di N3..N6)
    ws.cell(row=1, column=13, value="RINGKASAN RAMALAN").font = font_header
    ws.cell(row=1, column=13).fill = fill_panel_hdr
    ws.cell(row=1, column=13).alignment = Alignment(horizontal="left", vertical="center")
    ws.cell(row=1, column=14, value="Nilai").font = font_header
    ws.cell(row=1, column=14).fill = fill_panel_hdr
    ws.cell(row=1, column=14).alignment = align_center

    summary_rows = [
        (2, "Model", "Aditif" if is_add else "Multiplikatif", "@", fill_note),
        (3, "Alpha (α)", float(alpha), "0.00", fill_param),
        (4, "Beta (β)", float(beta), "0.00", fill_param),
        (5, "Gamma (γ)", float(gamma), "0.00", fill_param),
        (6, "Panjang musim (L)", int(L), "0", fill_note),
        (7, "MSE latih", float(mse_train) if mse_train is not None else "-", "#,##0.00" if mse_train is not None else "@", fill_note),
        (8, "RMSE latih", "=N7^0.5" if mse_train is not None else "-", "#,##0.00" if mse_train is not None else "@", fill_note),
        (9, "MAPE latih (%)", float(mape_train) if mape_train is not None and not np.isnan(mape_train) else "-", "0.000" if mape_train is not None and not np.isnan(mape_train) else "@", fill_note),
        (10, "MSE uji", float(mse_test) if mse_test is not None else "-", "#,##0.00" if mse_test is not None else "@", fill_note),
        (11, "RMSE uji", "=N10^0.5" if mse_test is not None else "-", "#,##0.00" if mse_test is not None else "@", fill_note),
        (12, "MAPE uji (%)", float(mape_test) if mape_test is not None and not np.isnan(mape_test) else "-", "0.000" if mape_test is not None and not np.isnan(mape_test) else "@", fill_note),
        (13, "Kriteria Lewis", lewis, "@", fill_note),
    ]
    for r_idx, lbl_s, val_s, fmt_s, bg_s in summary_rows:
        mc = ws.cell(row=r_idx, column=13, value=lbl_s)
        mc.font = font_regular
        mc.fill = bg_s
        mc.border = border_cell
        nc = ws.cell(row=r_idx, column=14, value=val_s)
        nc.font = font_bold
        nc.fill = bg_s
        nc.number_format = fmt_s
        nc.alignment = align_right if fmt_s != "@" else align_center
        nc.border = border_cell

    init_end_row = L + 1
    full_end_row = n_total + 1
    y_num_fmt = "#,##0" if np.all(np.mod(arr, 1) == 0) else "#,##0.00"
    prev_yr = None

    for idx in range(n_total):
        r = idx + 2
        ws.row_dimensions[r].height = 19
        d = dt[idx]
        yr = int(d.year)
        yr_val = yr if yr != prev_yr else None
        prev_yr = yr

        ws.cell(row=r, column=1, value=yr_val).alignment = align_center
        ws.cell(row=r, column=2, value=NAMA_BULAN_ID[int(d.month) - 1]).alignment = align_center
        c_c = ws.cell(row=r, column=3, value=float(arr[idx]))
        c_c.number_format = y_num_fmt
        c_c.alignment = align_right
        ws.cell(row=r, column=4, value=idx + 1).alignment = align_center

        if idx < L:
            r_fill = fill_init
            ws.cell(row=r, column=5, value=f"=C{r + L}-C{r}").number_format = y_num_fmt
            if idx == L - 1:
                ws.cell(row=r, column=6, value=f"=SUM(C2:C{init_end_row})/$N$6").number_format = "#,##0.0000"
                ws.cell(row=r, column=7, value=f"=SUM(E2:E{init_end_row})/($N$6^2)").number_format = "#,##0.0000"
            h_f = f"=C{r}-$F${init_end_row}" if is_add else f"=C{r}/$F${init_end_row}"
            ws.cell(row=r, column=8, value=h_f).number_format = "#,##0.0000" if is_add else "0.0000"
            ws.cell(row=r, column=11, value="Inisialisasi (musim ke-1)")
        else:
            r_fill = fill_train
            if is_add:
                f_f = f"=$N$3*(C{r}-H{r - L})+(1-$N$3)*(F{r - 1}+G{r - 1})"
                h_f = f"=$N$5*(C{r}-F{r})+(1-$N$5)*H{r - L}"
                i_f = f"=(F{r - 1}+G{r - 1})+H{r - L}"
            else:
                f_f = f"=$N$3*(C{r}/H{r - L})+(1-$N$3)*(F{r - 1}+G{r - 1})"
                h_f = f"=$N$5*(C{r}/F{r})+(1-$N$5)*H{r - L}"
                i_f = f"=(F{r - 1}+G{r - 1})*H{r - L}"
            g_f = f"=$N$4*(F{r}-F{r - 1})+(1-$N$4)*G{r - 1}"
            ws.cell(row=r, column=6, value=f_f).number_format = "#,##0.0000"
            ws.cell(row=r, column=7, value=g_f).number_format = "#,##0.0000"
            ws.cell(row=r, column=8, value=h_f).number_format = "#,##0.0000" if is_add else "0.0000"
            ws.cell(row=r, column=9, value=i_f).number_format = "#,##0.00"
            ws.cell(row=r, column=11, value="Pemulusan (seluruh data)")

        for c_i in range(1, 12):
            cell = ws.cell(row=r, column=c_i)
            cell.font = font_regular
            cell.fill = r_fill
            cell.border = border_cell

    last_dt = pd.Timestamp(dt.iloc[-1] if isinstance(dt, pd.Series) else dt[-1])
    future_dates = pd.date_range(start=last_dt + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    s_full_start = full_end_row - L + 1
    op_f = "+" if is_add else "*"

    for m_idx, f_dt in enumerate(future_dates, start=1):
        r = full_end_row + m_idx
        ws.row_dimensions[r].height = 19
        yr = int(f_dt.year)
        yr_val = yr if yr != prev_yr else None
        prev_yr = yr

        ws.cell(row=r, column=1, value=yr_val).alignment = align_center
        ws.cell(row=r, column=2, value=NAMA_BULAN_ID[int(f_dt.month) - 1]).alignment = align_center
        ws.cell(row=r, column=4, value=n_total + m_idx).alignment = align_center
        ws.cell(row=r, column=10, value=f"=D{r}-$D${full_end_row}").alignment = align_center
        i_future = (
            f"=($F${full_end_row}+$G${full_end_row}*J{r})"
            f"{op_f}INDEX($H${s_full_start}:$H${full_end_row},MOD(J{r}-1,$N$6)+1)"
        )
        ws.cell(row=r, column=9, value=i_future).number_format = "#,##0.00"
        ws.cell(row=r, column=11, value="Ramalan ke depan")

        for c_i in range(1, 12):
            cell = ws.cell(row=r, column=c_i)
            cell.font = font_bold if c_i == 9 else font_regular
            cell.fill = fill_test
            cell.border = border_cell

    ws.cell(row=15, column=13, value=f"Ramalan {horizon} Bulan ke Depan").font = font_header
    ws.cell(row=15, column=13).fill = fill_panel_hdr
    ws.cell(row=15, column=14, value="Ramalan").font = font_header
    ws.cell(row=15, column=14).fill = fill_panel_hdr
    ws.cell(row=15, column=14).alignment = align_center

    for m_idx, f_dt in enumerate(future_dates, start=1):
        rr = 15 + m_idx
        src_r = full_end_row + m_idx
        lbl_dt = f"{NAMA_BULAN_ID[int(f_dt.month) - 1]} {int(f_dt.year)}"
        c_m = ws.cell(row=rr, column=13, value=lbl_dt)
        c_m.font = font_regular
        c_m.fill = fill_param
        c_m.border = border_cell
        c_v = ws.cell(row=rr, column=14, value=f"=I{src_r}")
        c_v.font = font_bold
        c_v.fill = fill_param
        c_v.number_format = "#,##0.00"
        c_v.alignment = align_right
        c_v.border = border_cell

    s2_widths = {1: 8, 2: 8, 3: 18, 4: 10, 5: 14, 6: 16, 7: 14, 8: 16, 9: 18, 10: 8, 11: 24, 12: 3, 13: 28, 14: 16}
    for c_i, w in s2_widths.items():
        ws.column_dimensions[get_column_letter(c_i)].width = w

    chart = LineChart()
    chart.title = f"Aktual & Ramalan {horizon} Bulan ke Depan ({'Aditif' if is_add else 'Multiplikatif'})"
    chart.y_axis.title = value_label
    chart.x_axis.title = "Periode"
    chart.style = 2
    chart.width = 16
    chart.height = 9
    s2_last = full_end_row + horizon
    chart.add_data(Reference(ws, min_col=3, min_row=1, max_row=s2_last), titles_from_data=True)
    chart.add_data(Reference(ws, min_col=9, min_row=1, max_row=s2_last), titles_from_data=True)
    chart.set_categories(Reference(ws, min_col=4, min_row=2, max_row=s2_last))
    if len(chart.series) >= 2:
        chart.series[0].graphicalProperties.line.solidFill = "4B4549"
        chart.series[0].graphicalProperties.line.width = 24000
        chart.series[1].graphicalProperties.line.solidFill = "DB2777"
        chart.series[1].graphicalProperties.line.width = 24000
        chart.series[1].graphicalProperties.line.dashStyle = "dash"
    ws.add_chart(chart, f"M{17 + horizon}")
    ws.freeze_panes = "A2"

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()

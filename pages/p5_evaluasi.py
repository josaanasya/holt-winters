"""Halaman 5: Evaluasi Model — Perbandingan, Top 10 Grid Search, dan Residual (sesuai desain 5_Evaluasi_Model)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.holtwinters import GridSearchResult, evaluate_model, format_id_number, metrics, naive_seasonal
from pages.shared import (
    BULAN_SHORT,
    cached_grid_search,
    get_active_model_type,
    get_params,
    record_history,
    render_header,
    white_card,
)


def render_evaluasi_model(df: pd.DataFrame, val_info: dict[str, Any]) -> None:
    """Render halaman Evaluasi Model sesuai desain 5_Evaluasi_Model."""
    render_header(
        "Evaluasi Model",
        "Perbandingan model pada data uji dan hasil grid search",
    )

    if not val_info["ok"]:
        for err in val_info["errors"]:
            st.error(err)
        return

    y_all = df["nilai"].to_numpy(dtype=np.float64)
    L = int(st.session_state.season_length)
    n_train = min(max(2 * L, int(st.session_state.n_train)), len(y_all))
    n_test = len(y_all) - n_train
    active_m = get_active_model_type(val_info["can_multiplicative"])

    a_add, b_add, g_add = get_params("additive")
    ev_add = evaluate_model(y_all, n_train, a_add, b_add, g_add, L, "additive")

    ev_mul = None
    if val_info["can_multiplicative"]:
        a_mul, b_mul, g_mul = get_params("multiplicative")
        ev_mul = evaluate_model(y_all, n_train, a_mul, b_mul, g_mul, L, "multiplicative")

    naive_m = None
    if n_test > 0:
        naive_fc = naive_seasonal(y_all, n_train=n_train, season_length=L)
        naive_m = metrics(y_all[n_train:], naive_fc)

    # Kartu 1: Tabel Perbandingan Model
    with white_card():
        st.markdown("<div style='font-size:1.02rem;font-weight:700;color:#2E2A2D;margin-bottom:0.55rem;'>Perbandingan Model</div>", unsafe_allow_html=True)

        rows_html = ""
        rows_data = [
            (
                f"Aditif ({format_id_number(a_add, 2)} / {format_id_number(b_add, 2)} / {format_id_number(g_add, 2)})",
                format_id_number(ev_add.train_metrics.mse, 0),
                f"{format_id_number(ev_add.train_metrics.mape, 2)}%",
                format_id_number(ev_add.test_metrics.mse, 0) if ev_add.test_metrics else "–",
                f"{format_id_number(ev_add.test_metrics.mape, 2)}%" if ev_add.test_metrics else "–",
                ev_add.test_metrics.lewis if ev_add.test_metrics else ev_add.train_metrics.lewis,
                active_m == "additive",
            )
        ]
        if ev_mul is not None:
            rows_data.append(
                (
                    f"Multiplikatif ({format_id_number(a_mul, 2)} / {format_id_number(b_mul, 2)} / {format_id_number(g_mul, 2)})",
                    format_id_number(ev_mul.train_metrics.mse, 0),
                    f"{format_id_number(ev_mul.train_metrics.mape, 2)}%",
                    format_id_number(ev_mul.test_metrics.mse, 0) if ev_mul.test_metrics else "–",
                    f"{format_id_number(ev_mul.test_metrics.mape, 2)}%" if ev_mul.test_metrics else "–",
                    ev_mul.test_metrics.lewis if ev_mul.test_metrics else ev_mul.train_metrics.lewis,
                    active_m == "multiplicative",
                )
            )
        if naive_m is not None:
            rows_data.append(
                (
                    "Naif musiman (pembanding)",
                    "–",
                    "–",
                    format_id_number(naive_m.mse, 0),
                    f"{format_id_number(naive_m.mape, 2)}%",
                    naive_m.lewis,
                    False,
                )
            )

        for name, mse_tr, mape_tr, mse_te, mape_te, lewis, is_active in rows_data:
            bg = "background-color:#FDF2F8;font-weight:600;" if is_active else ""
            l_cls = (
                "hw-text-green"
                if lewis in ("Sangat baik", "Baik")
                else ("hw-text-amber" if lewis == "Cukup" else "hw-text-red")
            )
            rows_html += (
                f"<tr style='{bg}border-bottom:1px solid #F1ECEE;'>"
                f"<td style='padding:0.62rem 0.7rem;'>{name}</td>"
                f"<td style='padding:0.62rem 0.7rem;text-align:right;'>{mse_tr}</td>"
                f"<td style='padding:0.62rem 0.7rem;text-align:right;'>{mape_tr}</td>"
                f"<td style='padding:0.62rem 0.7rem;text-align:right;'>{mse_te}</td>"
                f"<td style='padding:0.62rem 0.7rem;text-align:right;font-weight:700;'>{mape_te}</td>"
                f"<td style='padding:0.62rem 0.7rem;'><span class='{l_cls}'>{lewis}</span></td>"
                f"</tr>"
            )

        st.markdown(
            f"""
            <div style="overflow-x:auto;">
            <table style="width:100%;border-collapse:collapse;font-size:0.86rem;color:#2E2A2D;">
                <thead>
                    <tr style="background:#F7F4F5;color:#6B6569;text-align:left;border-bottom:1px solid #EBE5E8;">
                        <th style="padding:0.6rem 0.7rem;">Model</th>
                        <th style="padding:0.6rem 0.7rem;text-align:right;">MSE latih</th>
                        <th style="padding:0.6rem 0.7rem;text-align:right;">MAPE latih</th>
                        <th style="padding:0.6rem 0.7rem;text-align:right;">MSE uji</th>
                        <th style="padding:0.6rem 0.7rem;text-align:right;">MAPE uji</th>
                        <th style="padding:0.6rem 0.7rem;">Kriteria Lewis</th>
                    </tr>
                </thead>
                <tbody>{rows_html}</tbody>
            </table>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Baris Bawah: Kiri (Top 10 Grid Search) + Kanan (Residual Data Uji)
    col_gs, col_res = st.columns([1.05, 1], gap="medium")

    with col_gs:
        with white_card():
            gs_hdr, gs_btn_col = st.columns([2, 1])
            with gs_hdr:
                st.markdown(
                    "<div style='font-size:1.0rem;font-weight:700;color:#2E2A2D;padding-top:0.2rem;'>Top 10 Grid Search (urut MSE latih)</div>",
                    unsafe_allow_html=True,
                )
            with gs_btn_col:
                run_gs = st.button("Hitung Top 10", use_container_width=True, key="btn_eval_gs")

            gs_res: GridSearchResult | None = (
                st.session_state.gs_result_add if active_m == "additive" else st.session_state.gs_result_mul
            )
            if run_gs or gs_res is None:
                with st.spinner("Menjalankan grid search tervektorisasi..."):
                    gs_res = cached_grid_search(
                        tuple(float(v) for v in y_all[:n_train]),
                        tuple(float(v) for v in y_all[n_train:]),
                        L,
                        active_m,
                        float(st.session_state.gs_step),
                    )
                    if active_m == "additive":
                        st.session_state.gs_result_add = gs_res
                    else:
                        st.session_state.gs_result_mul = gs_res
                    if run_gs:
                        record_history(df, val_info, "Grid Search")

            top_df = gs_res.top_results
            gs_rows_html = ""
            for _, r in top_df.iterrows():
                rk = int(r["Peringkat"])
                bg = "background-color:#FDF2F8;" if rk == 1 else ""
                mape_u = "-" if pd.isna(r["MAPE Uji (%)"]) else format_id_number(r["MAPE Uji (%)"], 2)
                gs_rows_html += (
                    f"<tr style='{bg}border-bottom:1px solid #F1ECEE;'>"
                    f"<td style='padding:0.42rem 0.5rem;'>{rk}</td>"
                    f"<td style='padding:0.42rem 0.5rem;'>{format_id_number(r['Alpha'], 2)}</td>"
                    f"<td style='padding:0.42rem 0.5rem;'>{format_id_number(r['Beta'], 2)}</td>"
                    f"<td style='padding:0.42rem 0.5rem;'>{format_id_number(r['Gamma'], 2)}</td>"
                    f"<td style='padding:0.42rem 0.5rem;text-align:right;'>{format_id_number(r['MSE Latih'], 0)}</td>"
                    f"<td style='padding:0.42rem 0.5rem;text-align:right;'>{format_id_number(r['MAPE Latih (%)'], 2)}</td>"
                    f"<td style='padding:0.42rem 0.5rem;text-align:right;'>{mape_u}</td>"
                    f"</tr>"
                )

            st.markdown(
                f"""
                <div style="overflow-x:auto;">
                <table style="width:100%;border-collapse:collapse;font-size:0.82rem;color:#2E2A2D;">
                    <thead>
                        <tr style="border-bottom:1px solid #EBE5E8;color:#6B6569;text-align:left;">
                            <th style="padding:0.45rem 0.5rem;">#</th>
                            <th style="padding:0.45rem 0.5rem;">α</th>
                            <th style="padding:0.45rem 0.5rem;">β</th>
                            <th style="padding:0.45rem 0.5rem;">γ</th>
                            <th style="padding:0.45rem 0.5rem;text-align:right;">MSE latih</th>
                            <th style="padding:0.45rem 0.5rem;text-align:right;">MAPE latih</th>
                            <th style="padding:0.45rem 0.5rem;text-align:right;">MAPE uji</th>
                        </tr>
                    </thead>
                    <tbody>{gs_rows_html}</tbody>
                </table>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                """
                <div class="hw-callout">
                    <b>⚠ Peringatan overfitting:</b> parameter terbaik di data latih belum tentu terbaik
                    di data uji. Pilih parameter dari data latih saja.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_res:
        with white_card():
            ev_active = ev_add if active_m == "additive" else (ev_mul or ev_add)
            if n_test > 0:
                test_dates = pd.to_datetime(df["tanggal"].iloc[n_train:])
                yr_te = int(test_dates.iloc[0].year)
                st.markdown(
                    f"<div style='font-size:1.0rem;font-weight:700;color:#2E2A2D;margin-bottom:0.35rem;'>Residual (Error) Data Uji {yr_te}</div>",
                    unsafe_allow_html=True,
                )
                errs = ev_active.test_error
                x_lbls = [BULAN_SHORT[int(d.month) - 1] for d in test_dates]
            else:
                st.markdown(
                    "<div style='font-size:1.0rem;font-weight:700;color:#2E2A2D;margin-bottom:0.35rem;'>Residual (Error) Data Latih</div>",
                    unsafe_allow_html=True,
                )
                errs = ev_active.train_result.error[L:]
                x_lbls = [format_month_short(pd.Timestamp(d)) for d in df["tanggal"].iloc[L:]]

            bar_colors = ["#DB2777" if e >= 0 else "#9CA3AF" for e in errs]
            fig = go.Figure(
                go.Bar(
                    x=x_lbls,
                    y=errs,
                    marker_color=bar_colors,
                    hovertemplate="%{x}: %{y:,.2f}<extra></extra>",
                )
            )
            fig.add_hline(y=0, line_width=1.2, line_color="#6B6569")
            fig.update_layout(
                height=310,
                margin=dict(l=10, r=10, t=20, b=20),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=True, gridcolor="#F3F0F1", zeroline=False),
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

            if st.session_state.is_sample_gorontalo:
                note_res = (
                    "Batang abu = ramalan lebih tinggi dari aktual, batang pink = lebih rendah. "
                    "Error terbesar di Okt–Des 2019, karena penumpang turun sekitar 24% dari 2018 "
                    "dan model belum menyesuaikan."
                )
            else:
                note_res = (
                    "Batang abu = ramalan lebih tinggi dari aktual (error negatif), "
                    "batang pink = ramalan lebih rendah dari aktual (error positif)."
                )
            st.markdown(f"<div class='hw-callout'>{note_res}</div>", unsafe_allow_html=True)

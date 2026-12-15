"""Halaman 1: Dashboard Overview (sesuai desain 1_Dashboard)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.holtwinters import format_id_number
from pages.shared import (
    BULAN_SHORT,
    build_future_forecast,
    compute_evaluation,
    format_month_full,
    format_month_short,
    get_active_model_type,
    render_header,
    render_kpi_card,
    white_card,
)


def render_dashboard(df: pd.DataFrame, val_info: dict[str, Any]) -> None:
    """Render halaman Dashboard Overview."""
    mtype = get_active_model_type(val_info["can_multiplicative"])
    model_lbl = "Aditif" if mtype == "additive" else "Multiplikatif"
    render_header(
        "Dashboard Overview",
        f"Peramalan {st.session_state.value_label.lower()} · Holt-Winters {model_lbl}",
    )

    if not val_info["ok"]:
        for err in val_info["errors"]:
            st.error(err)
        st.info("Silakan lengkapi atau perbaiki data di menu **Data Penumpang**.")
        return

    ev = compute_evaluation(df, mtype)
    L = ev.season_length
    n_train = ev.n_train
    n_test = ev.n_test
    unit = st.session_state.unit_label or ""

    # 1. KPI: Penumpang Terakhir
    last_val = float(df["nilai"].iloc[-1])
    prev_val = float(df["nilai"].iloc[-2])
    diff_last = last_val - prev_val
    last_dt = pd.Timestamp(df["tanggal"].iloc[-1])
    prev_dt = pd.Timestamp(df["tanggal"].iloc[-2])
    arrow_last = "▲" if diff_last >= 0 else "▼"
    cls_last = "hw-text-green" if diff_last >= 0 else "hw-text-pink"
    sub_last = (
        f"{format_month_short(last_dt)} · "
        f"<span class='{cls_last}'>{arrow_last} {format_id_number(abs(diff_last), 0)} "
        f"vs {BULAN_SHORT[int(prev_dt.month) - 1]}</span>"
    )

    # 2. KPI: Ramalan Bulan Depan (latih ulang seluruh data)
    fdf = build_future_forecast(df, mtype, horizon=1)
    next_fc = float(fdf["Ramalan"].iloc[0])
    next_dt = pd.Timestamp(fdf["Tanggal"].iloc[0])
    diff_fc = next_fc - last_val
    arrow_fc = "▲" if diff_fc >= 0 else "▼"
    cls_fc = "hw-text-green" if diff_fc >= 0 else "hw-text-pink"
    sub_fc = (
        f"{format_month_full(next_dt)} · "
        f"<span class='{cls_fc}'>{arrow_fc} {format_id_number(abs(diff_fc), 0)} "
        f"vs {BULAN_SHORT[int(last_dt.month) - 1]}</span>"
    )

    # 3. KPI: Model Terpilih
    sub_model = (
        f"α {format_id_number(ev.alpha, 2)} · β {format_id_number(ev.beta, 2)} · "
        f"γ {format_id_number(ev.gamma, 2)} · L {L}"
    )

    # 4. KPI: Akurasi Prediksi (100 - MAPE uji)
    if ev.test_metrics is not None and not np.isnan(ev.test_metrics.mape):
        mape_ref = ev.test_metrics.mape
        lewis_ref = ev.test_metrics.lewis
        acc_val = max(0.0, 100.0 - mape_ref)
        acc_str = f"{format_id_number(acc_val, 1)}%"
        mape_lbl = f"MAPE uji {format_id_number(mape_ref, 2)}%"
    elif not np.isnan(ev.train_metrics.mape):
        mape_ref = ev.train_metrics.mape
        lewis_ref = ev.train_metrics.lewis
        acc_val = max(0.0, 100.0 - mape_ref)
        acc_str = f"{format_id_number(acc_val, 1)}%"
        mape_lbl = f"MAPE latih {format_id_number(mape_ref, 2)}%"
    else:
        acc_val = 0.0
        lewis_ref = ev.train_metrics.lewis
        acc_str = "-"
        mape_lbl = "MAPE tidak terdefinisi (ada nilai 0)"

    lewis_cls = "hw-text-green" if lewis_ref in ("Sangat baik", "Baik") else "hw-text-amber"
    sub_acc = f"{mape_lbl} · <span class='{lewis_cls}'>{lewis_ref}</span>"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            f"{st.session_state.value_label.split()[0].upper()} TERAKHIR",
            format_id_number(last_val, 0),
            unit,
            sub_last,
        )
    with c2:
        render_kpi_card("RAMALAN BULAN DEPAN", format_id_number(next_fc, 0), unit, sub_fc)
    with c3:
        render_kpi_card("MODEL TERPILIH", model_lbl, "", sub_model)
    with c4:
        render_kpi_card("AKURASI PREDIKSI", acc_str, "", sub_acc)

    # Baris Utama: Grafik (kiri) + Ringkasan & Catatan Sistem (kanan)
    col_chart, col_summary = st.columns([2.05, 1], gap="medium")

    with col_chart:
        with white_card():
            yr_tr_s = int(pd.Timestamp(df["tanggal"].iloc[0]).year)
            yr_tr_e = int(pd.Timestamp(df["tanggal"].iloc[n_train - 1]).year)
            if n_test > 0:
                yr_te_s = int(pd.Timestamp(df["tanggal"].iloc[n_train]).year)
                yr_te_e = int(pd.Timestamp(df["tanggal"].iloc[-1]).year)
                te_span = f"{yr_te_s}" if yr_te_s == yr_te_e else f"{yr_te_s}–{yr_te_e}"
                span_txt = f"Data latih {yr_tr_s}–{yr_tr_e} · Data uji {te_span}"
            else:
                span_txt = f"Data latih {yr_tr_s}–{yr_tr_e}"

            st.markdown(
                f"""
                <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;margin-bottom:0.25rem;">
                    <span style="font-size:1.02rem;font-weight:700;color:#2E2A2D;">Tren &amp; Prediksi (Holt-Winters)</span>
                    <span style="font-size:0.78rem;color:#8A8388;">{span_txt}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            fc_all = np.concatenate([ev.train_result.forecast, ev.test_forecast])
            fig = go.Figure()

            if n_test > 0:
                fig.add_vrect(
                    x0=df["tanggal"].iloc[n_train],
                    x1=df["tanggal"].iloc[-1],
                    fillcolor="rgba(251, 207, 232, 0.36)",
                    layer="below",
                    line_width=0,
                )

            fig.add_trace(
                go.Scatter(
                    x=df["tanggal"],
                    y=df["nilai"],
                    mode="lines",
                    name="Aktual",
                    line=dict(color="#4B4549", width=2.3, dash="solid"),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=df["tanggal"].iloc[L:],
                    y=fc_all[L:],
                    mode="lines",
                    name="Prediksi",
                    line=dict(color="#DB2777", width=2.2, dash="dash"),
                )
            )
            if n_test > 0:
                fig.add_trace(
                    go.Scatter(
                        x=[None],
                        y=[None],
                        mode="markers",
                        name=f"Periode uji ({te_span})",
                        marker=dict(size=10, symbol="square", color="#DB2777"),
                    )
                )

            fig.update_layout(
                height=360,
                margin=dict(l=12, r=12, t=28, b=16),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FAFAFB",
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                xaxis=dict(showgrid=False, title=""),
                yaxis=dict(gridcolor="#EFECEE", title=""),
            )
            st.plotly_chart(fig, use_container_width=True)

    with col_summary:
        with white_card():
            df_yr = df.copy()
            df_yr["tahun"] = df_yr["tanggal"].dt.year
            df_yr["bulan"] = df_yr["tanggal"].dt.month
            avg_by_m = df_yr.groupby("bulan")["nilai"].mean()
            peak_m_num = int(avg_by_m.idxmax())
            peak_m_short = BULAN_SHORT[peak_m_num - 1]

            st.markdown(
                f"""
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.55rem;">
                    <span style="font-size:1.02rem;font-weight:700;color:#2E2A2D;">Ringkasan</span>
                    <span class="hw-chip">Musim Puncak: {peak_m_short}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            years = sorted(df_yr["tahun"].unique())
            if len(years) >= 2:
                y_prev, y_last = int(years[-2]), int(years[-1])
                tot_prev = float(df_yr[df_yr["tahun"] == y_prev]["nilai"].sum())
                tot_last = float(df_yr[df_yr["tahun"] == y_last]["nilai"].sum())
                pct_chg = ((tot_last - tot_prev) / tot_prev * 100.0) if tot_prev != 0 else 0.0
                chg_arrow = "▲" if pct_chg >= 0 else "▼"
                chg_cls = "hw-text-green" if pct_chg >= 0 else "hw-text-pink"

                last_yr_df = df_yr[df_yr["tahun"] == y_last]
                peak_row = last_yr_df.loc[last_yr_df["nilai"].idxmax()]
                peak_full_m = format_month_full(pd.Timestamp(peak_row["tanggal"])).split()[0]
                peak_val = float(peak_row["nilai"])

                st.markdown(
                    f"""
                    <div class="hw-kv-row"><span class="hw-kv-key">Total {y_prev}</span><span class="hw-kv-val">{format_id_number(tot_prev, 0)}</span></div>
                    <div class="hw-kv-row"><span class="hw-kv-key">Total {y_last}</span><span class="hw-kv-val">{format_id_number(tot_last, 0)}</span></div>
                    <div class="hw-kv-row"><span class="hw-kv-key">Perubahan</span><span class="{chg_cls}">{chg_arrow} {format_id_number(abs(pct_chg), 1)}%</span></div>
                    <div class="hw-kv-row" style="border-bottom:none;"><span class="hw-kv-key">Bulan puncak {y_last}</span><span class="hw-kv-val">{peak_full_m} ({format_id_number(peak_val, 0)})</span></div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                tot_all = float(df_yr["nilai"].sum())
                st.markdown(
                    f"""
                    <div class="hw-kv-row"><span class="hw-kv-key">Total periode</span><span class="hw-kv-val">{format_id_number(tot_all, 0)}</span></div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='margin-top:0.85rem;font-weight:700;color:#2E2A2D;font-size:0.95rem;'>Catatan Sistem</div>", unsafe_allow_html=True)
            if st.session_state.is_sample_gorontalo:
                note_text = (
                    "Tahun 2019 turun sekitar 24% dari 2018 (247.924 dibanding 327.925), "
                    "sehingga error uji naik. Ini pergeseran level yang tidak bisa diprediksi model."
                )
            else:
                note_text = (
                    f"Model {model_lbl} dievaluasi pada {n_train} bulan latih dan {n_test} bulan uji "
                    f"dengan akurasi {format_id_number(acc_val, 1)}% ({lewis_ref})."
                )
            st.markdown(f'<div class="hw-callout">{note_text}</div>', unsafe_allow_html=True)

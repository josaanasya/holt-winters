"""Halaman 3: Prediksi HW — Parameter kiri, grafik & ramalan kanan (sesuai desain 2_Prediksi_HW)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.holtwinters import format_id_number, metrics, naive_seasonal
from pages.shared import (
    build_future_forecast,
    cached_grid_search,
    compute_evaluation,
    format_month_short,
    get_active_model_type,
    record_history,
    render_header,
    white_card,
)


def render_prediksi_hw(df: pd.DataFrame, val_info: dict[str, Any]) -> None:
    """Render halaman Prediksi HW sesuai desain 2_Prediksi_HW."""
    render_header(
        f"Prediksi {st.session_state.value_label.split()[0]} (Holt-Winters)",
        "Atur parameter lalu tekan Proses Prediksi",
    )

    if not val_info["ok"]:
        for err in val_info["errors"]:
            st.error(err)
        return

    n_total = len(df)
    col_left, col_right = st.columns([1, 2.15], gap="medium")

    with col_left:
        with white_card():
            st.markdown("<div style='font-size:1.02rem;font-weight:700;color:#2E2A2D;margin-bottom:0.5rem;'>Parameter Prediksi</div>", unsafe_allow_html=True)

            model_opts = ["Aditif", "Multiplikatif"] if val_info["can_multiplicative"] else ["Aditif"]
            cur_idx = model_opts.index(st.session_state.model_choice) if st.session_state.model_choice in model_opts else 0
            sel_model = st.selectbox("Jenis Model", model_opts, index=cur_idx)
            st.session_state.model_choice = sel_model
            mtype = get_active_model_type(val_info["can_multiplicative"])

            if mtype == "additive":
                st.session_state.alpha_add = st.slider("Alpha (α) · level", 0.01, 0.99, float(st.session_state.alpha_add), 0.01)
                st.session_state.beta_add = st.slider("Beta (β) · tren", 0.01, 0.99, float(st.session_state.beta_add), 0.01)
                st.session_state.gamma_add = st.slider("Gamma (γ) · musiman", 0.01, 0.99, float(st.session_state.gamma_add), 0.01)
            else:
                st.session_state.alpha_mul = st.slider("Alpha (α) · level", 0.01, 0.99, float(st.session_state.alpha_mul), 0.01)
                st.session_state.beta_mul = st.slider("Beta (β) · tren", 0.01, 0.99, float(st.session_state.beta_mul), 0.01)
                st.session_state.gamma_mul = st.slider("Gamma (γ) · musiman", 0.01, 0.99, float(st.session_state.gamma_mul), 0.01)

            st.caption("Semakin mendekati 1, semakin responsif terhadap data terbaru.")

            prev_L = int(st.session_state.season_length)
            prev_n_train = int(st.session_state.n_train)
            max_L = max(2, min(24, n_total // 2))
            st.session_state.season_length = st.number_input(
                "Panjang musim (L)",
                min_value=2,
                max_value=max_L,
                value=min(prev_L, max_L),
                step=1,
            )
            L = int(st.session_state.season_length)
            min_train = 2 * L
            if n_total > min_train:
                max_test = n_total - min_train
                cur_test = min(max(1, n_total - prev_n_train), max_test)
                n_test_sel = st.slider("Jumlah bulan data uji", 1, max_test, cur_test)
                st.session_state.n_train = n_total - n_test_sel
            else:
                st.session_state.n_train = min_train

            if int(st.session_state.season_length) != prev_L or int(st.session_state.n_train) != prev_n_train:
                st.session_state.gs_result_add = None
                st.session_state.gs_result_mul = None

            n_train = int(st.session_state.n_train)
            n_test = n_total - n_train
            st.markdown(
                f"<div class='hw-kv-row' style='border-bottom:none;'><span class='hw-kv-key'>Data latih / uji</span><span class='hw-kv-val'>{n_train} / {n_test} bulan</span></div>",
                unsafe_allow_html=True,
            )

            st.session_state.horizon = st.select_slider(
                "Horizon ramalan (bulan)",
                options=[6, 12, 18, 24],
                value=int(st.session_state.horizon) if int(st.session_state.horizon) in (6, 12, 18, 24) else 12,
            )

            if st.button("Proses Prediksi", type="primary", use_container_width=True, key="btn_process_pred"):
                record_history(df, val_info, "Prediksi HW")
                st.toast("Hasil prediksi disimpan ke Riwayat.")

            gs_step = st.selectbox(
                "Langkah Grid Search",
                [0.01, 0.02, 0.05],
                index=[0.01, 0.02, 0.05].index(float(st.session_state.gs_step)) if float(st.session_state.gs_step) in (0.01, 0.02, 0.05) else 0,
                format_func=lambda x: f"Langkah {format_id_number(x, 2)}",
            )
            st.session_state.gs_step = float(gs_step)

            if st.button("Cari Parameter Terbaik (Grid Search)", use_container_width=True, key="btn_grid_search_pred"):
                y_all = df["nilai"].to_numpy(dtype=np.float64)
                with st.spinner("Menjalankan grid search tervektorisasi..."):
                    gs = cached_grid_search(
                        tuple(float(v) for v in y_all[:n_train]),
                        tuple(float(v) for v in y_all[n_train:]),
                        L,
                        mtype,
                        float(gs_step),
                    )
                if mtype == "additive":
                    st.session_state.gs_result_add = gs
                    st.session_state.alpha_add = gs.best_alpha
                    st.session_state.beta_add = gs.best_beta
                    st.session_state.gamma_add = gs.best_gamma
                else:
                    st.session_state.gs_result_mul = gs
                    st.session_state.alpha_mul = gs.best_alpha
                    st.session_state.beta_mul = gs.best_beta
                    st.session_state.gamma_mul = gs.best_gamma
                record_history(df, val_info, "Grid Search")
                st.toast("Hasil Grid Search disimpan ke Riwayat.")
                st.rerun()

        # Hitung evaluasi dan ramalan ke depan setelah parameter siap
        ev = compute_evaluation(df, mtype)
        horizon = int(st.session_state.horizon)
        fdf = build_future_forecast(df, mtype, horizon=horizon)
        next_dt = pd.Timestamp(fdf["Tanggal"].iloc[0])
        next_val = float(fdf["Ramalan"].iloc[0])

        # Kartu Ramalan Bulan Depan di bawah Parameter Prediksi
        with white_card():
            st.markdown(
                f"""
                <div style="text-align:center;padding:0.4rem 0;">
                    <div style="font-size:0.75rem;font-weight:600;letter-spacing:0.05em;color:#8A8388;text-transform:uppercase;">
                        RAMALAN {format_month_short(next_dt).upper()}
                    </div>
                    <div style="font-size:36px;font-weight:800;color:#DB2777;line-height:1.15;margin:0.25rem 0;">
                        {format_id_number(next_val, 0)}
                    </div>
                    <div style="font-size:0.82rem;color:#8A8388;">
                        {st.session_state.value_label.lower()}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_right:
        # Grafik Aktual vs Prediksi + Ramalan Masa Depan
        with white_card():
            future_yr = int(pd.Timestamp(fdf["Tanggal"].iloc[0]).year)
            st.markdown(
                f"<div style='font-size:1.02rem;font-weight:700;color:#2E2A2D;margin-bottom:0.2rem;'>Grafik Perbandingan Aktual vs Prediksi (+{horizon} bulan ke depan)</div>",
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
            conn_x = [df["tanggal"].iloc[-1]] + list(fdf["Tanggal"])
            conn_y = [float(df["nilai"].iloc[-1])] + list(fdf["Ramalan"])
            fig.add_trace(
                go.Scatter(
                    x=conn_x,
                    y=conn_y,
                    mode="lines",
                    name=f"Ramalan {future_yr}",
                    line=dict(color="#EC4899", width=2.6, dash="solid"),
                )
            )

            fig.update_layout(
                height=340,
                margin=dict(l=12, r=12, t=28, b=12),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FAFAFB",
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                xaxis=dict(showgrid=False),
                yaxis=dict(gridcolor="#EFECEE"),
            )
            st.plotly_chart(fig, use_container_width=True)

        # Baris Bawah Kanan: Akurasi Metode + Tabel Ramalan 6..24 Bulan ke Depan
        c_acc, c_tbl = st.columns(2, gap="medium")
        with c_acc:
            with white_card():
                st.markdown("<div style='font-size:1.0rem;font-weight:700;color:#2E2A2D;margin-bottom:0.4rem;'>Akurasi Metode</div>", unsafe_allow_html=True)
                if ev.test_metrics is not None:
                    m_show = ev.test_metrics
                    lbl_suf = "uji"
                    naive_m = metrics(df["nilai"].to_numpy(float)[n_train:], naive_seasonal(df["nilai"].to_numpy(float), n_train, L))
                else:
                    m_show = ev.train_metrics
                    lbl_suf = "latih"
                    naive_m = None

                st.markdown(
                    f"""
                    <div class="hw-kv-row"><span class="hw-kv-key">MSE {lbl_suf}</span><span class="hw-kv-val">{format_id_number(m_show.mse, 0)}</span></div>
                    <div class="hw-kv-row"><span class="hw-kv-key">RMSE {lbl_suf}</span><span class="hw-kv-val">{format_id_number(m_show.rmse, 0)}</span></div>
                    <div class="hw-kv-row"><span class="hw-kv-key">MAE {lbl_suf}</span><span class="hw-kv-val">{format_id_number(m_show.mae, 0)}</span></div>
                    <div class="hw-kv-row"><span class="hw-kv-key">MAPE {lbl_suf}</span><span class="hw-kv-val">{format_id_number(m_show.mape, 2)}%</span></div>
                    <div class="hw-kv-row"><span class="hw-kv-key">Kriteria Lewis</span><span class="hw-kv-val">{m_show.lewis}</span></div>
                    """
                    + (
                        f"<div class='hw-kv-row' style='border-bottom:none;'><span class='hw-kv-key'>Naif musiman (MAPE)</span><span class='hw-kv-val'>{format_id_number(naive_m.mape, 2)}%</span></div>"
                        if naive_m is not None
                        else ""
                    ),
                    unsafe_allow_html=True,
                )

        with c_tbl:
            with white_card():
                n_show_tbl = min(6, len(fdf)) if horizon == 12 else len(fdf)
                show_toggle = st.checkbox(f"Tampilkan seluruh {horizon} bulan", value=(horizon != 12), key="chk_all_fc")
                disp_fdf = fdf if show_toggle else fdf.head(6)
                st.markdown(
                    f"<div style='font-size:1.0rem;font-weight:700;color:#2E2A2D;margin-bottom:0.4rem;'>Ramalan {len(disp_fdf)} Bulan ke Depan</div>",
                    unsafe_allow_html=True,
                )
                tbl_df = pd.DataFrame(
                    {
                        "Bulan": disp_fdf["Bulan"],
                        f"Ramalan ({st.session_state.unit_label or 'nilai'})": disp_fdf["Ramalan"].map(
                            lambda x: format_id_number(x, 0)
                        ),
                    }
                )
                st.dataframe(tbl_df, use_container_width=True, hide_index=True, height=235)

"""Halaman Unduh Hasil — Pilihan file jelas dan mudah dipahami orang awam."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from core.excel_export import create_forecast_excel, create_holt_winters_excel
from core.holtwinters import (
    build_calculation_table,
    format_csv_calculation_table,
    format_id_number,
)
from pages.shared import (
    BULAN_SHORT,
    build_future_forecast,
    compute_evaluation,
    format_month_short,
    get_active_model_type,
    render_header,
    white_card,
)


def render_unduh_hasil(df: pd.DataFrame, val_info: dict[str, Any]) -> None:
    """Render halaman Unduh Hasil dengan nama file & perbedaan yang jelas bagi orang awam."""
    render_header("Unduh Hasil", "Pilih file yang ingin diunduh sesuai kebutuhan Anda")

    if not val_info["ok"]:
        for err in val_info["errors"]:
            st.error(err)
        return

    # Pemilih model langsung di halaman Unduh agar jelas Aditif atau Multiplikatif
    model_opts = ["Aditif", "Multiplikatif"] if val_info["can_multiplicative"] else ["Aditif"]
    cur_idx = model_opts.index(st.session_state.model_choice) if st.session_state.model_choice in model_opts else 0
    sel_model = st.radio(
        "Model yang diunduh:",
        model_opts,
        index=cur_idx,
        horizontal=True,
        key="unduh_model_radio",
    )
    st.session_state.model_choice = sel_model

    mtype = get_active_model_type(val_info["can_multiplicative"])
    model_lbl = "Aditif" if mtype == "additive" else "Multiplikatif"
    ev = compute_evaluation(df, mtype)
    horizon = int(st.session_state.horizon)
    calc_df = build_calculation_table(df["tanggal"], df["nilai"], ev)
    csv_calc_df = format_csv_calculation_table(calc_df)
    future_df = build_future_forecast(df, mtype, horizon=horizon)

    csv_future_df = pd.DataFrame(
        {
            "Tahun": pd.to_datetime(future_df["Tanggal"]).dt.year.astype(int),
            "Bulan": [BULAN_SHORT[int(d.month) - 1] for d in pd.to_datetime(future_df["Tanggal"])],
            "Bulan_Tahun": future_df["Bulan"],
            "Periode": future_df["Periode"].astype(int),
            "m": future_df["m"].astype(int),
            "Ramalan": future_df["Ramalan"],
        }
    )

    y_np = df["nilai"].to_numpy(dtype=float)

    xlsx_full_bytes = create_holt_winters_excel(
        dates=df["tanggal"],
        y_all=y_np,
        n_train=ev.n_train,
        alpha=ev.alpha,
        beta=ev.beta,
        gamma=ev.gamma,
        season_length=ev.season_length,
        model_type=mtype,  # type: ignore[arg-type]
        value_label=st.session_state.value_label,
        source_note=st.session_state.source_note,
        horizon=horizon,
    )

    xlsx_calc_bytes = create_holt_winters_excel(
        dates=df["tanggal"],
        y_all=y_np,
        n_train=ev.n_train,
        alpha=ev.alpha,
        beta=ev.beta,
        gamma=ev.gamma,
        season_length=ev.season_length,
        model_type=mtype,  # type: ignore[arg-type]
        value_label=st.session_state.value_label,
        source_note=st.session_state.source_note,
        horizon=0,
    )

    xlsx_fc_bytes = create_forecast_excel(
        dates=df["tanggal"],
        y_all=y_np,
        alpha=ev.alpha,
        beta=ev.beta,
        gamma=ev.gamma,
        season_length=ev.season_length,
        model_type=mtype,  # type: ignore[arg-type]
        value_label=st.session_state.value_label,
        horizon=horizon,
        mse_train=ev.train_metrics.mse,
        mape_train=ev.train_metrics.mape,
        mse_test=ev.test_metrics.mse if ev.test_metrics else None,
        mape_test=ev.test_metrics.mape if ev.test_metrics else None,
        lewis=ev.test_metrics.lewis if ev.test_metrics else ev.train_metrics.lewis,
    )

    csv_calc = csv_calc_df.to_csv(index=False).encode("utf-8-sig")
    csv_fc = csv_future_df.to_csv(index=False).encode("utf-8-sig")

    # 1. File Lengkap (Disarankan untuk kebanyakan pengguna)
    with white_card():
        c_txt, c_btn = st.columns([3.3, 1.4])
        with c_txt:
            st.markdown(
                f"<div style='font-weight:700;color:#1F2937;font-size:1.0rem;padding-top:0.25rem;'>"
                f"<span class='hw-chip' style='margin-right:0.45rem;'>Disarankan</span>"
                f"1. Laporan Lengkap — {model_lbl} (Hitungan + Ramalan)"
                f"</div>",
                unsafe_allow_html=True,
            )
        with c_btn:
            st.download_button(
                f"⬇ Unduh Excel ({model_lbl})",
                data=xlsx_full_bytes,
                file_name=f"Holt_Winters_{model_lbl}_Lengkap.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
                use_container_width=True,
                key="dl_excel_btn",
            )

    # 2. Khusus Tabel Perhitungan
    with white_card():
        c_txt, c_xl, c_cs = st.columns([2.8, 1.1, 0.8])
        with c_txt:
            st.markdown(
                f"<div style='font-weight:700;color:#1F2937;font-size:0.98rem;padding-top:0.25rem;'>"
                f"<span class='hw-chip-grey' style='margin-right:0.45rem;'>Khusus Hitungan</span>"
                f"2. Tabel Perhitungan Langkah — {model_lbl}"
                f"</div>",
                unsafe_allow_html=True,
            )
        with c_xl:
            st.download_button(
                "⬇ Excel",
                data=xlsx_calc_bytes,
                file_name=f"Perhitungan_HW_{model_lbl}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                key="dl_xlsx_calc_btn",
            )
        with c_cs:
            st.download_button(
                "CSV",
                data=csv_calc,
                file_name=f"Perhitungan_HW_{model_lbl}.csv",
                mime="text/csv",
                use_container_width=True,
                key="dl_csv_calc_btn",
            )

    # 3. Khusus Ramalan ke Depan
    with white_card():
        c_txt, c_xl, c_cs = st.columns([2.8, 1.1, 0.8])
        with c_txt:
            st.markdown(
                f"<div style='font-weight:700;color:#1F2937;font-size:0.98rem;padding-top:0.25rem;'>"
                f"<span class='hw-chip-grey' style='margin-right:0.45rem;'>Khusus Ramalan</span>"
                f"3. Ramalan {horizon} Bulan ke Depan — {model_lbl}"
                f"</div>",
                unsafe_allow_html=True,
            )
        with c_xl:
            st.download_button(
                "⬇ Excel",
                data=xlsx_fc_bytes,
                file_name=f"Ramalan_HW_{model_lbl}_{horizon}bulan.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                key="dl_xlsx_fc_btn",
            )
        with c_cs:
            st.download_button(
                "CSV",
                data=csv_fc,
                file_name=f"Ramalan_HW_{model_lbl}_{horizon}bulan.csv",
                mime="text/csv",
                use_container_width=True,
                key="dl_csv_fc_btn",
            )

    # Kartu Ringkasan yang Akan Diunduh + strip horizontal
    with white_card():
        st.markdown(
            "<div style='font-size:1.0rem;font-weight:700;color:#1F2937;margin-bottom:0.45rem;'>Ringkasan yang Akan Diunduh</div>",
            unsafe_allow_html=True,
        )
        start_lbl = format_month_short(pd.Timestamp(df["tanggal"].iloc[0]))
        end_lbl = format_month_short(pd.Timestamp(df["tanggal"].iloc[-1]))
        if ev.test_metrics is not None:
            m_show = ev.test_metrics
            m_tag = "uji"
        else:
            m_show = ev.train_metrics
            m_tag = "latih"

        mape_val_txt = "-" if np.isnan(m_show.mape) else f"{format_id_number(m_show.mape, 2)}%"
        st.markdown(
            f"""
            <div class="hw-kv-row"><span class="hw-kv-key">Model</span><span class="hw-kv-val">Holt-Winters {model_lbl}</span></div>
            <div class="hw-kv-row"><span class="hw-kv-key">Parameter</span><span class="hw-kv-val">α {format_id_number(ev.alpha, 2)} · β {format_id_number(ev.beta, 2)} · γ {format_id_number(ev.gamma, 2)} · L {ev.season_length}</span></div>
            <div class="hw-kv-row"><span class="hw-kv-key">Data</span><span class="hw-kv-val">{len(df)} bulan ({start_lbl} – {end_lbl})</span></div>
            <div class="hw-kv-row"><span class="hw-kv-key">MSE / RMSE / MAE {m_tag}</span><span class="hw-kv-val">{format_id_number(m_show.mse, 0)} / {format_id_number(m_show.rmse, 0)} / {format_id_number(m_show.mae, 0)}</span></div>
            <div class="hw-kv-row" style="border-bottom:none;"><span class="hw-kv-key">MAPE {m_tag}</span><span class="hw-kv-val">{mape_val_txt} ({m_show.lewis})</span></div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"<div style='font-size:0.92rem;font-weight:700;color:#1F2937;margin:0.85rem 0 0.45rem 0;'>Ramalan {min(12, len(future_df))} Bulan ke Depan</div>",
            unsafe_allow_html=True,
        )
        strip_df = future_df.head(12)
        ths = "".join(f"<th style='padding:0.45rem 0.5rem;text-align:left;'>{m}</th>" for m in strip_df["Bulan_Pendek"])
        tds = "".join(f"<td style='padding:0.5rem 0.5rem;font-weight:500;'>{format_id_number(v, 0)}</td>" for v in strip_df["Ramalan"])
        st.markdown(
            f"""
            <div style="overflow-x:auto;">
            <table style="width:100%;border-collapse:collapse;font-size:0.82rem;color:#1F2937;">
                <thead><tr style="background:#FAF7F8;color:#6B7280;">{ths}</tr></thead>
                <tbody><tr style="border-bottom:1px solid #F3ECEF;">{tds}</tr></tbody>
            </table>
            </div>
            """,
            unsafe_allow_html=True,
        )

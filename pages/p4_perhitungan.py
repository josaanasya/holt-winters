"""Halaman 4: Perhitungan Langkah demi Langkah (sesuai desain 4_Perhitungan_Langkah)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from core.holtwinters import build_calculation_table, format_id_number
from pages.shared import (
    BULAN_SHORT,
    compute_evaluation,
    format_month_short,
    get_active_model_type,
    render_header,
    white_card,
)


def _style_rows(df_raw: pd.DataFrame, df_disp: pd.DataFrame) -> Any:
    """Beri warna baris berbeda untuk Inisialisasi, Latih, dan Uji."""
    kets = df_raw["Keterangan"].tolist()

    def row_style(row: pd.Series) -> list[str]:
        ket = kets[row.name]
        if "Inisialisasi" in ket:
            bg = "background-color: #FCE7F3; color: #2E2A2D;"
        elif "uji" in ket:
            bg = "background-color: #FEF9C3; color: #2E2A2D;"
        else:
            bg = "background-color: #FFFFFF; color: #2E2A2D;"
        return [bg] * len(row)

    return df_disp.style.apply(row_style, axis=1)


def render_perhitungan_langkah(df: pd.DataFrame, val_info: dict[str, Any]) -> None:
    """Render halaman Perhitungan Langkah demi Langkah sesuai desain 4_Perhitungan_Langkah."""
    mtype = get_active_model_type(val_info["can_multiplicative"])
    model_lbl = "Aditif" if mtype == "additive" else "Multiplikatif"

    if not val_info["ok"]:
        render_header("Perhitungan Langkah demi Langkah", "Data belum valid")
        for err in val_info["errors"]:
            st.error(err)
        return

    ev = compute_evaluation(df, mtype)
    L = ev.season_length
    n_train = ev.n_train
    is_add = mtype == "additive"

    render_header(
        "Perhitungan Langkah demi Langkah",
        f"Model Holt-Winters {model_lbl} · α {format_id_number(ev.alpha, 2)} · "
        f"β {format_id_number(ev.beta, 2)} · γ {format_id_number(ev.gamma, 2)} · L {L}",
    )

    calc_df = build_calculation_table(df["tanggal"], df["nilai"], ev)
    init = ev.train_result.init

    # Baris Atas: Kiri (Rumus + Nilai Awal), Kanan (Contoh Hitungan Satu Baris)
    col_l, col_r = st.columns([1.15, 1], gap="medium")

    with col_l:
        with white_card():
            st.markdown(
                f"<div style='font-size:1.0rem;font-weight:700;color:#2E2A2D;margin-bottom:0.45rem;'>Rumus ({model_lbl})</div>",
                unsafe_allow_html=True,
            )
            if is_add:
                st.latex(
                    r"\begin{aligned}"
                    r"\text{Forecast:}\quad F_t &= A_{t-1} + T_{t-1} + S_{t-L} \\"
                    r"\text{Level:}\quad A_t &= \alpha(Y_t - S_{t-L}) + (1-\alpha)(A_{t-1} + T_{t-1}) \\"
                    r"\text{Tren:}\quad T_t &= \beta(A_t - A_{t-1}) + (1-\beta)T_{t-1} \\"
                    r"\text{Musiman:}\quad S_t &= \gamma(Y_t - A_t) + (1-\gamma)S_{t-L}"
                    r"\end{aligned}"
                )
            else:
                st.latex(
                    r"\begin{aligned}"
                    r"\text{Forecast:}\quad F_t &= (A_{t-1} + T_{t-1}) \cdot S_{t-L} \\"
                    r"\text{Level:}\quad A_t &= \alpha(Y_t / S_{t-L}) + (1-\alpha)(A_{t-1} + T_{t-1}) \\"
                    r"\text{Tren:}\quad T_t &= \beta(A_t - A_{t-1}) + (1-\beta)T_{t-1} \\"
                    r"\text{Musiman:}\quad S_t &= \gamma(Y_t / A_t) + (1-\gamma)S_{t-L}"
                    r"\end{aligned}"
                )

            st.markdown(
                "<div style='font-size:0.95rem;font-weight:700;color:#2E2A2D;margin:0.65rem 0 0.35rem 0;'>Nilai Awal (tahun pertama)</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<span class='hw-chip'>A<sub>{L}</sub> = {format_id_number(init.a_init, 0)}</span>"
                f"<span class='hw-chip'>T<sub>{L}</sub> = {format_id_number(init.t_init, 2)}</span>",
                unsafe_allow_html=True,
            )
            st.caption(f"Musiman awal Sᵢ = {'Yᵢ − A_' + str(L) if is_add else 'Yᵢ / A_' + str(L)}")

            chips_html = ""
            for i in range(L):
                m_idx = int(pd.Timestamp(df["tanggal"].iloc[i]).month) - 1
                m_lbl = BULAN_SHORT[m_idx]
                s_dec = 0 if is_add and float(init.s_init[i]).is_integer() else (2 if is_add else 4)
                chips_html += f"<span class='hw-chip'>{m_lbl} {format_id_number(init.s_init[i], s_dec)}</span>"
            st.markdown(chips_html, unsafe_allow_html=True)

    with col_r:
        with white_card():
            st.markdown(
                "<div style='font-size:1.0rem;font-weight:700;color:#2E2A2D;margin-bottom:0.35rem;'>Contoh Hitungan Satu Baris</div>",
                unsafe_allow_html=True,
            )
            if len(df) > L:
                t_sel = st.slider(
                    "Pilih periode t",
                    min_value=L + 1,
                    max_value=len(df),
                    value=L + 1,
                    key="calc_step_slider",
                )
                idx = t_sel - 1
                row_lbl = format_month_short(pd.Timestamp(df["tanggal"].iloc[idx]))
                st.caption(f"Periode terpilih: **{t_sel} ({row_lbl})**")

                y_t = float(calc_df.loc[idx, "Y"])
                f_t = float(calc_df.loc[idx, "Forecast"])
                e_t = float(calc_df.loc[idx, "Error"])

                if t_sel <= n_train:
                    a_prev = float(calc_df.loc[idx - 1, "At"])
                    t_prev = float(calc_df.loc[idx - 1, "Tt"])
                    s_prev = float(calc_df.loc[idx - L, "St"])
                    a_t = float(calc_df.loc[idx, "At"])
                    tr_t = float(calc_df.loc[idx, "Tt"])
                    s_t = float(calc_df.loc[idx, "St"])
                    oma = 1.0 - ev.alpha
                    omb = 1.0 - ev.beta
                    omg = 1.0 - ev.gamma

                    op1 = "−" if is_add else "÷"
                    op2 = "+" if is_add else "×"
                    s_prev_str = f"({format_id_number(s_prev, 2)})" if s_prev < 0 else format_id_number(s_prev, 2 if is_add else 4)

                    box_html = f"""
                    <div class="hw-callout" style="background:#F8F6F7;border-left:3.5px solid #EC4899;">
                        <div><b>A<sub>{t_sel}</sub></b> = {format_id_number(ev.alpha, 2)}×({format_id_number(y_t, 0)} {op1} {s_prev_str}) + {format_id_number(oma, 2)}×({format_id_number(a_prev, 2)} + {format_id_number(t_prev, 2)}) = <b>{format_id_number(a_t, 2)}</b></div>
                        <div style="margin-top:0.35rem;"><b>T<sub>{t_sel}</sub></b> = {format_id_number(ev.beta, 2)}×({format_id_number(a_t, 2)} − {format_id_number(a_prev, 2)}) + {format_id_number(omb, 2)}×{format_id_number(t_prev, 2)} = <b>{format_id_number(tr_t, 2)}</b></div>
                        <div style="margin-top:0.35rem;"><b>S<sub>{t_sel}</sub></b> = {format_id_number(ev.gamma, 2)}×({format_id_number(y_t, 0)} {op1} {format_id_number(a_t, 2)}) + {format_id_number(omg, 2)}×{s_prev_str} = <b>{format_id_number(s_t, 2 if is_add else 4)}</b></div>
                        <div style="margin-top:0.35rem;"><b>F<sub>{t_sel}</sub></b> = {'(' if not is_add else ''}{format_id_number(a_prev, 2)} + {format_id_number(t_prev, 2)}{')' if not is_add else ''} {op2} {s_prev_str} = <b>{format_id_number(f_t, 2)}</b> · Error = <b>{format_id_number(e_t, 2)}</b></div>
                    </div>
                    """
                    st.markdown(box_html, unsafe_allow_html=True)
                else:
                    m_step = int(calc_df.loc[idx, "m"])
                    a_n = float(calc_df.loc[n_train - 1, "At"])
                    t_n = float(calc_df.loc[n_train - 1, "Tt"])
                    s_idx_p = n_train - L + ((m_step - 1) % L) + 1
                    s_used = float(calc_df.loc[s_idx_p - 1, "St"])
                    op2 = "+" if is_add else "×"
                    s_u_str = f"({format_id_number(s_used, 2)})" if s_used < 0 else format_id_number(s_used, 2 if is_add else 4)
                    box_html = f"""
                    <div class="hw-callout" style="background:#F8F6F7;border-left:3.5px solid #EC4899;">
                        <div><b>Data Uji (m = {m_step})</b> · Memakai A<sub>{n_train}</sub>, T<sub>{n_train}</sub>, dan S<sub>{s_idx_p}</sub></div>
                        <div style="margin-top:0.35rem;"><b>F<sub>{t_sel}</sub></b> = {'(' if not is_add else ''}{format_id_number(a_n, 2)} + {m_step}×{format_id_number(t_n, 2)}{')' if not is_add else ''} {op2} {s_u_str} = <b>{format_id_number(f_t, 2)}</b></div>
                        <div style="margin-top:0.35rem;"><b>Y<sub>{t_sel}</sub></b> = {format_id_number(y_t, 0)} · <b>Error</b> = <b>{format_id_number(e_t, 2)}</b> · <b>APE</b> = <b>{format_id_number(float(calc_df.loc[idx, 'APE']), 2)}%</b></div>
                    </div>
                    """
                    st.markdown(box_html, unsafe_allow_html=True)

    # Baris Bawah: Tabel Pemulusan Persis Kolom Excel
    with white_card():
        t_hdr, t_flt, t_leg = st.columns([1.4, 1.8, 1.3])
        with t_hdr:
            st.markdown("<div style='font-size:1.02rem;font-weight:700;color:#2E2A2D;padding-top:0.25rem;'>Tabel Pemulusan</div>", unsafe_allow_html=True)
        with t_flt:
            filter_opt = st.radio(
                "Tampilkan baris",
                ["Semua", "Inisialisasi", "Latih", "Uji"],
                horizontal=True,
                label_visibility="collapsed",
                key="calc_table_filter",
            )
        with t_leg:
            st.markdown(
                "<div style='text-align:right;font-size:0.78rem;color:#8A8388;padding-top:0.35rem;'>"
                "<span style='color:#F472B6;'>■</span> Inisialisasi &nbsp;"
                "<span style='color:#2E2A2D;'>■</span> Latih &nbsp;"
                "<span style='color:#EAB308;'>■</span> Uji</div>",
                unsafe_allow_html=True,
            )

        if filter_opt == "Inisialisasi":
            sub_raw = calc_df[calc_df["Keterangan"].str.contains("Inisialisasi")].reset_index(drop=True)
        elif filter_opt == "Latih":
            sub_raw = calc_df[calc_df["Keterangan"].str.contains("latih")].reset_index(drop=True)
        elif filter_opt == "Uji":
            sub_raw = calc_df[calc_df["Keterangan"].str.contains("uji")].reset_index(drop=True)
        else:
            sub_raw = calc_df.reset_index(drop=True)

        s_dec = 2 if is_add else 4
        disp_df = pd.DataFrame(
            {
                "Tahun": sub_raw["Tahun"].map(lambda x: "" if pd.isna(x) else str(int(x))),
                "Bulan": sub_raw["Bulan"],
                "Y": sub_raw["Y"].map(lambda x: format_id_number(x, 0) if float(x).is_integer() else format_id_number(x, 2)),
                "Periode": sub_raw["Periode"].astype(int),
                "Y(L+t)-Y(t)": sub_raw["Selisih"].map(lambda x: "" if pd.isna(x) else format_id_number(x, 0)),
                "A (level)": sub_raw["At"].map(lambda x: "" if pd.isna(x) else format_id_number(x, 2)),
                "T (tren)": sub_raw["Tt"].map(lambda x: "" if pd.isna(x) else format_id_number(x, 2)),
                "S (musiman)": sub_raw["St"].map(lambda x: "" if pd.isna(x) else format_id_number(x, s_dec)),
                "Forecast": sub_raw["Forecast"].map(lambda x: "" if pd.isna(x) else format_id_number(x, 2)),
                "Error": sub_raw["Error"].map(lambda x: "" if pd.isna(x) else format_id_number(x, 2)),
                "ABS Error": sub_raw["ABS_Error"].map(lambda x: "" if pd.isna(x) else format_id_number(x, 2)),
                "Error²": sub_raw["Error2"].map(lambda x: "" if pd.isna(x) else format_id_number(x, 0)),
                "APE (%)": sub_raw["APE"].map(lambda x: "" if pd.isna(x) else format_id_number(x, 2)),
                "m": sub_raw["m"].map(lambda x: "" if pd.isna(x) else str(int(x))),
            }
        )
        st.dataframe(_style_rows(sub_raw, disp_df), use_container_width=True, height=420, hide_index=True)
        st.caption(f"Menampilkan {len(sub_raw)} dari {len(calc_df)} baris · tabel lengkap berumus hidup tersedia di menu Unduh Hasil.")

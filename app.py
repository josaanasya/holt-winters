"""Aplikasi Web Peramalan Deret Waktu Metode Holt-Winters.

Antarmuka minimalis nuansa pink dengan navbar atas responsif dan riwayat SQLite lokal.
"""

from __future__ import annotations

import streamlit as st

from pages.p1_dashboard import render_dashboard
from pages.p2_data import render_data_penumpang
from pages.p3_prediksi import render_prediksi_hw
from pages.p4_perhitungan import render_perhitungan_langkah
from pages.p5_evaluasi import render_evaluasi_model
from pages.p6_unduh import render_unduh_hasil
from pages.p7_riwayat import render_riwayat
from pages.shared import (
    get_standardized_df,
    init_session_state,
    inject_custom_css,
    render_footer,
    render_top_navbar,
    validate_dataframe,
)

st.set_page_config(
    page_title="Holt-Winters Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def main() -> None:
    """Titik masuk utama aplikasi Holt-Winters."""
    inject_custom_css()
    init_session_state()

    df = get_standardized_df()
    val_info = validate_dataframe(df, int(st.session_state.season_length))
    page = render_top_navbar()

    if page == "Dashboard":
        render_dashboard(df, val_info)
    elif page == "Data":
        render_data_penumpang(df, val_info)
    elif page == "Prediksi":
        render_prediksi_hw(df, val_info)
    elif page == "Perhitungan":
        render_perhitungan_langkah(df, val_info)
    elif page == "Evaluasi":
        render_evaluasi_model(df, val_info)
    elif page == "Riwayat":
        render_riwayat(df, val_info)
    elif page == "Unduh":
        render_unduh_hasil(df, val_info)

    render_footer()


if __name__ == "__main__":
    main()

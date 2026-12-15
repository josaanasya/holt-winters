"""Halaman Riwayat (Track Record): mencatat setiap pencarian, dataset, dan hasil prediksi."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.history_store import (
    clear_history,
    delete_history_entry,
    list_history,
)
from core.holtwinters import format_id_number
from pages.shared import (
    record_history,
    render_header,
    render_kpi_card,
    restore_from_history,
    validate_dataframe,
    white_card,
)


def render_riwayat(df: pd.DataFrame, val_info: dict) -> None:
    """Render halaman Track Record / Riwayat Analisis."""
    render_header(
        "Riwayat Analisis",
        "Track record dataset, parameter, dan hasil peramalan yang pernah dijalankan",
    )

    all_rows = list_history(limit=200)

    # Baris aksi cepat di atas
    c_act1, c_act2, c_act3 = st.columns([1.8, 1.1, 1.1])
    with c_act1:
        search_q = st.text_input(
            "Cari riwayat",
            placeholder="Cari nama dataset, jenis aksi, atau kategori...",
            label_visibility="collapsed",
            key="history_search",
        )
    with c_act2:
        model_flt = st.selectbox(
            "Filter model",
            ["Semua", "Aditif", "Multiplikatif"],
            label_visibility="collapsed",
            key="history_model_filter",
        )
    with c_act3:
        if st.button("＋ Simpan Kondisi Sekarang", type="primary", use_container_width=True, key="btn_save_now"):
            v_info = validate_dataframe(df, int(st.session_state.season_length))
            if v_info["ok"]:
                record_history(df, v_info, "Simpan Manual")
                st.success("Tersimpan ke riwayat!")
                st.rerun()
            else:
                st.error("Data aktif belum valid untuk disimpan.")

    # Ringkasan KPI Riwayat
    total_cnt = len(all_rows)
    best_mape = None
    best_ds = "-"
    if all_rows:
        with_test = [r for r in all_rows if r["mape_test"] is not None]
        if with_test:
            best_row = min(with_test, key=lambda r: float(r["mape_test"]))
            best_mape = float(best_row["mape_test"])
            best_ds = str(best_row["dataset_name"])

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("TOTAL RIWAYAT", str(total_cnt), "catatan", "Tersimpan otomatis di SQLite lokal")
    with k2:
        latest_txt = str(all_rows[0]["created_at"])[:16] if all_rows else "-"
        latest_act = str(all_rows[0]["action_type"]) if all_rows else "Belum ada aktivitas"
        render_kpi_card("TERAKHIR DISIMPAN", latest_txt if all_rows else "-", "", latest_act)
    with k3:
        render_kpi_card(
            "MAPE UJI TERBAIK",
            f"{format_id_number(best_mape, 2)}%" if best_mape is not None else "-",
            "",
            best_ds,
        )

    filtered = list_history(limit=100, search=search_q, model_filter=model_flt)

    with white_card():
        h_l, h_csv, h_clr = st.columns([2.2, 1, 1])
        with h_l:
            st.markdown(
                f"<div style='font-size:1.0rem;font-weight:700;color:#1F2937;padding-top:0.25rem;'>Daftar Track Record ({len(filtered)})</div>",
                unsafe_allow_html=True,
            )
        with h_csv:
            if filtered:
                exp_df = pd.DataFrame(filtered).drop(columns=["dataset_json"], errors="ignore")
                csv_bytes = exp_df.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "⬇ Ekspor CSV",
                    data=csv_bytes,
                    file_name="Riwayat_Holt_Winters.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key="btn_export_history_csv",
                )
        with h_clr:
            if filtered:
                if st.button("Bersihkan Semua", use_container_width=True, key="btn_clear_history"):
                    clear_history()
                    st.rerun()

        if not filtered:
            st.info(
                "Belum ada riwayat tersimpan. Lakukan **Proses Prediksi**, **Grid Search**, atau **Simpan Kondisi Sekarang** untuk mencatat track record."
            )
            return

        st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)

        for item in filtered:
            eid = int(item["id"])
            m_lbl = "Aditif" if item["model_type"] == "additive" else "Multiplikatif"
            mape_str = (
                f"MAPE uji {format_id_number(item['mape_test'], 2)}%"
                if item["mape_test"] is not None
                else f"MAPE latih {format_id_number(item['mape_train'], 2)}%"
            )
            fc_str = (
                f"Ramalan {item['next_label']}: <b>{format_id_number(item['next_forecast'], 0)}</b>"
                if item["next_forecast"] is not None
                else ""
            )

            col_info, col_load, col_del = st.columns([3.4, 1.0, 0.45])
            with col_info:
                st.markdown(
                    f"""
                    <div style="padding:0.25rem 0;">
                        <div style="display:flex;align-items:center;flex-wrap:wrap;gap:0.45rem;margin-bottom:0.2rem;">
                            <span class="hw-chip">{item['action_type']}</span>
                            <span style="font-weight:700;color:#1F2937;font-size:0.93rem;">{item['dataset_name']}</span>
                            <span style="color:#6B7280;font-size:0.78rem;">· {item['created_at']}</span>
                        </div>
                        <div style="font-size:0.82rem;color:#4B5563;">
                            Model <b>{m_lbl}</b> · α {format_id_number(item['alpha'], 2)} · β {format_id_number(item['beta'], 2)} · γ {format_id_number(item['gamma'], 2)} · L {item['season_length']} ({item['n_train']}/{item['n_test']})
                            &nbsp;|&nbsp; <span class="hw-text-pink">{mape_str}</span> ({item['lewis']})
                            {(' &nbsp;|&nbsp; ' + fc_str) if fc_str else ''}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with col_load:
                if st.button("Muat Ulang", key=f"load_hist_{eid}", use_container_width=True):
                    restore_from_history(item, target_page="Prediksi")
                    st.rerun()
            with col_del:
                if st.button("🗑️", key=f"del_hist_{eid}", help="Hapus catatan ini", use_container_width=True):
                    delete_history_entry(eid)
                    st.rerun()

            st.markdown("<hr style='margin:0.25rem 0;border:none;border-top:1px solid #F3ECEF;'>", unsafe_allow_html=True)

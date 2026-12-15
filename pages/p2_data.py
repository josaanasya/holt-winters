"""Halaman 2: Data Penumpang — Tabel dengan hapus per baris, tambah data, impor, dan validasi."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from core.holtwinters import format_id_number
from pages.shared import (
    apply_new_dataset,
    auto_detect_columns,
    format_month_short,
    load_sample_gorontalo,
    parse_uploaded_file,
    record_history,
    render_header,
    render_kpi_card,
    validate_dataframe,
    white_card,
)


def render_data_penumpang(df: pd.DataFrame, val_info: dict[str, Any]) -> None:
    """Render halaman manajemen data sesuai desain 3_Data_Penumpang."""
    n_rows = len(df)
    start_lbl = format_month_short(pd.Timestamp(df["tanggal"].iloc[0])) if n_rows else "-"
    end_lbl = format_month_short(pd.Timestamp(df["tanggal"].iloc[-1])) if n_rows else "-"

    render_header(
        "Data Deret Waktu",
        f"Data bulanan {st.session_state.value_label.lower()}, {start_lbl} – {end_lbl}",
    )

    n_train = min(int(st.session_state.n_train), n_rows)
    n_test = max(0, n_rows - n_train)
    vals = pd.to_numeric(df["nilai"], errors="coerce").dropna()

    c1, c2, c3 = st.columns(3)
    with c1:
        status_sub = (
            "<span class='hw-text-green'>Valid</span> · tanpa bulan kosong"
            if val_info["ok"]
            else f"<span class='hw-text-red'>Perlu perbaikan</span> · {len(val_info['errors'])} catatan"
        )
        render_kpi_card("JUMLAH DATA", str(n_rows), "bulan", status_sub)
    with c2:
        render_kpi_card("PERIODE", f"{start_lbl} – {end_lbl}", "", f"Latih {n_train} bulan · Uji {n_test} bulan")
    with c3:
        avg_v = float(vals.mean()) if len(vals) else 0.0
        min_v = float(vals.min()) if len(vals) else 0.0
        max_v = float(vals.max()) if len(vals) else 0.0
        render_kpi_card(
            "RATA-RATA PER BULAN",
            format_id_number(avg_v, 0),
            st.session_state.unit_label or "",
            f"Min {format_id_number(min_v, 0)} · Maks {format_id_number(max_v, 0)}",
        )

    for err in val_info["errors"]:
        st.error(err)
    for warn in val_info["warnings"]:
        st.warning(warn)

    # Kartu Tabel Data dengan 3 tombol aksi di header kanan
    with white_card():
        h_left, h_imp, h_smp, h_add = st.columns([2.2, 1.15, 1.1, 1.05])
        with h_left:
            st.markdown("<div style='font-size:1.05rem;font-weight:700;color:#2E2A2D;padding-top:0.35rem;'>Tabel Data</div>", unsafe_allow_html=True)
        with h_imp:
            if st.button("⬆ Impor Excel/CSV", use_container_width=True, key="btn_toggle_import"):
                st.session_state.show_import_panel = not st.session_state.get("show_import_panel", False)
                st.session_state.show_add_panel = False
        with h_smp:
            if st.button("Pakai Data Contoh", use_container_width=True, key="btn_use_sample"):
                sample_df = load_sample_gorontalo()
                apply_new_dataset(
                    sample_df,
                    value_label="Penumpang berangkat",
                    unit_label="orang",
                    source_note="Jumlah penumpang BERANGKAT di bandara Provinsi Gorontalo, Jan 2015 – Des 2019 (60 bulan), BPS / Portal Data Indonesia.",
                    is_sample=True,
                )
                st.session_state.show_import_panel = False
                st.session_state.show_add_panel = False
                st.rerun()
        with h_add:
            if st.button("+ Tambah Data", type="primary", use_container_width=True, key="btn_toggle_add"):
                st.session_state.show_add_panel = not st.session_state.get("show_add_panel", False)
                st.session_state.show_import_panel = False

        # Panel Impor Excel / CSV / Tempel Teks
        if st.session_state.get("show_import_panel", False):
            st.divider()
            imp_t1, imp_t2 = st.tabs(["Unggah Excel / CSV", "Tempel Data / Buat Baru"])
            with imp_t1:
                up = st.file_uploader("Pilih file `.csv`, `.xlsx`, atau `.xls`", type=["csv", "xlsx", "xls"], key="data_uploader")
                if up is not None:
                    try:
                        raw_df = parse_uploaded_file(up)
                        det_d, det_v = auto_detect_columns(raw_df)
                        ca, cb, cc, cd = st.columns(4)
                        with ca:
                            d_col = st.selectbox("Kolom tanggal", list(raw_df.columns), index=list(raw_df.columns).index(det_d))
                        with cb:
                            v_col = st.selectbox("Kolom nilai", list(raw_df.columns), index=list(raw_df.columns).index(det_v))
                        with cc:
                            v_lbl = st.text_input("Nama data", value=str(v_col))
                        with cd:
                            u_lbl = st.text_input("Satuan", value="")
                        if st.button("Terapkan File", type="primary", key="btn_apply_upload"):
                            p_dates = pd.to_datetime(raw_df[d_col], errors="coerce")
                            raw_v = raw_df[v_col]
                            if raw_v.dtype == object:
                                raw_v = raw_v.astype(str).str.replace(",", ".", regex=False)
                            p_vals = pd.to_numeric(raw_v, errors="coerce")
                            if p_dates.isna().any() or p_vals.isna().any():
                                st.error("Sebagian baris tanggal atau nilai tidak valid.")
                            else:
                                new_df = pd.DataFrame({"tanggal": p_dates, "nilai": p_vals, "keterangan": v_lbl})
                                apply_new_dataset(new_df, v_lbl, u_lbl, f"File unggahan: {up.name}", is_sample=False)
                                record_history(new_df, validate_dataframe(new_df, int(st.session_state.season_length)), "Input Data")
                                st.session_state.show_import_panel = False
                                st.rerun()
                    except Exception as exc:
                        st.error(f"Gagal membaca file: {exc}")

            with imp_t2:
                st.caption("Tempel daftar angka (tiap baris/koma) atau pasangan `YYYY-MM-DD,nilai` untuk mengganti seluruh data dengan data Anda sendiri.")
                pm1, pm2, pm3, pm4 = st.columns(4)
                with pm1:
                    s_yr = st.number_input("Tahun mulai", 1990, 2100, 2022)
                with pm2:
                    s_mo = st.number_input("Bulan mulai", 1, 12, 1)
                with pm3:
                    p_lbl = st.text_input("Nama data", value="Data Sendiri", key="paste_lbl")
                with pm4:
                    p_unit = st.text_input("Satuan", value="unit", key="paste_unit")
                txt = st.text_area("Tempel angka di sini:", height=130, key="paste_area")
                if st.button("Simpan Data Tempelan", type="primary", key="btn_apply_paste"):
                    try:
                        lines = [ln.strip() for ln in txt.strip().splitlines() if ln.strip()]
                        if not lines:
                            st.error("Input masih kosong.")
                        elif "," in lines[0] or ";" in lines[0] or "\t" in lines[0]:
                            rows = []
                            for ln in lines:
                                parts = [p.strip() for p in ln.replace(";", ",").replace("\t", ",").split(",") if p.strip()]
                                rows.append((pd.to_datetime(parts[0]), float(parts[1])))
                            new_df = pd.DataFrame(rows, columns=["tanggal", "nilai"])
                        else:
                            vals_in = [float(tok) for tok in txt.replace(",", " ").replace(";", " ").split()]
                            dates_in = pd.date_range(start=pd.Timestamp(int(s_yr), int(s_mo), 1), periods=len(vals_in), freq="MS")
                            new_df = pd.DataFrame({"tanggal": dates_in, "nilai": vals_in})
                        new_df["keterangan"] = p_lbl
                        apply_new_dataset(new_df, p_lbl, p_unit, "Input manual pengguna", is_sample=False)
                        record_history(new_df, validate_dataframe(new_df, int(st.session_state.season_length)), "Input Data")
                        st.session_state.show_import_panel = False
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Format data tidak valid: {exc}")

        # Panel + Tambah Data (satu baris baru)
        if st.session_state.get("show_add_panel", False):
            st.divider()
            next_default_dt = (
                pd.Timestamp(df["tanggal"].iloc[-1]) + pd.offsets.MonthBegin(1)
                if n_rows > 0
                else pd.Timestamp("2024-01-01")
            )
            a1, a2, a3, a4 = st.columns([1.2, 1.4, 1.2, 1])
            with a1:
                add_dt = st.date_input("Bulan (Tanggal)", value=next_default_dt.date(), key="add_row_dt")
            with a2:
                add_ket = st.text_input("Keterangan", value=st.session_state.value_label, key="add_row_ket")
            with a3:
                add_val = st.number_input("Jumlah", min_value=0.0, value=0.0, step=1.0, key="add_row_val")
            with a4:
                st.write("")
                if st.button("Simpan Baris", type="primary", use_container_width=True, key="btn_save_row"):
                    new_row = pd.DataFrame(
                        {
                            "tanggal": [pd.Timestamp(add_dt)],
                            "nilai": [float(add_val)],
                            "keterangan": [add_ket.strip() or st.session_state.value_label],
                        }
                    )
                    combined = pd.concat([df, new_row], ignore_index=True)
                    apply_new_dataset(
                        combined,
                        st.session_state.value_label,
                        st.session_state.unit_label,
                        st.session_state.source_note,
                        is_sample=False,
                    )
                    record_history(combined, validate_dataframe(combined, int(st.session_state.season_length)), "Input Data")
                    st.session_state.show_add_panel = False
                    st.rerun()

        st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)

        # Tabel interaktif ramah mobile (bisa edit, tambah, atau hapus baris langsung)
        editor_df = pd.DataFrame(
            {
                "Bulan": pd.to_datetime(df["tanggal"]).dt.date,
                "Keterangan": df["keterangan"],
                f"Jumlah ({st.session_state.unit_label or 'nilai'})": df["nilai"].astype(float),
                "Peran": ["Uji" if i >= n_train else "Latih" for i in range(n_rows)],
            }
        ).iloc[::-1].reset_index(drop=True)

        val_col_name = f"Jumlah ({st.session_state.unit_label or 'nilai'})"
        edited = st.data_editor(
            editor_df,
            num_rows="dynamic",
            use_container_width=True,
            height=380,
            disabled=["Peran"],
            column_config={
                "Bulan": st.column_config.DateColumn("Bulan", format="MMM YYYY", required=True),
                "Keterangan": st.column_config.TextColumn("Keterangan", required=True),
                val_col_name: st.column_config.NumberColumn(val_col_name, required=True, format="%.2f"),
                "Peran": st.column_config.TextColumn("Peran"),
            },
            key="data_table_editor",
        )

        f_left, f_right = st.columns([2.6, 1.1])
        with f_left:
            st.caption(
                f"Total {n_rows} data · Klik sel untuk mengubah atau centang baris untuk menghapus. "
                "Peringatan: nilai nol tidak diperbolehkan untuk model multiplikatif."
            )
        with f_right:
            if st.button("Simpan Perubahan Tabel", use_container_width=True, key="btn_save_table_edits"):
                clean_ed = edited.dropna(subset=["Bulan", val_col_name]).copy()
                if len(clean_ed) < 2:
                    st.warning("Minimal sisakan beberapa baris atau impor data baru.")
                else:
                    upd_df = pd.DataFrame(
                        {
                            "tanggal": pd.to_datetime(clean_ed["Bulan"]),
                            "nilai": pd.to_numeric(clean_ed[val_col_name], errors="coerce"),
                            "keterangan": clean_ed["Keterangan"].fillna(st.session_state.value_label).astype(str),
                        }
                    )
                    apply_new_dataset(
                        upd_df,
                        st.session_state.value_label,
                        st.session_state.unit_label,
                        st.session_state.source_note,
                        is_sample=False,
                    )
                    record_history(upd_df, validate_dataframe(upd_df, int(st.session_state.season_length)), "Input Data")
                    st.rerun()

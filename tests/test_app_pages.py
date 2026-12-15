"""Pengujian antarmuka Streamlit untuk seluruh 7 halaman navbar atas dan fitur riwayat."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

from pages.shared import MENU_ITEMS


def test_all_seven_pages_minimalist_ui_and_history(tmp_path, monkeypatch) -> None:
    """Navigasikan 7 halaman navbar atas, pastikan tanpa Josa/Lusi, dan uji Riwayat."""
    import core.history_store as hs

    test_db = tmp_path / "ui_history.db"
    monkeypatch.setattr(hs, "DEFAULT_DB_PATH", test_db)

    # Pastikan signature default di shared juga mengarah ke test_db
    import inspect
    assert hs.DEFAULT_DB_PATH == test_db
    _ = inspect.getsource(hs.save_history_entry)

    at = AppTest.from_file("app.py", default_timeout=60)
    at.run()
    assert not at.exception, f"Exception pada Dashboard: {at.exception}"
    assert len(at.error) == 0

    all_md = "\n".join(m.value for m in at.get("markdown"))
    assert "Holt-Winters" in all_md
    assert "Josa" not in all_md
    assert "Lusi" not in all_md

    for page_name in MENU_ITEMS:
        nav_radio = next(r for r in at.get("radio") if r.label == "Navigasi")
        nav_radio.set_value(page_name).run()
        assert not at.exception, f"Exception pada halaman {page_name}: {at.exception}"
        assert len(at.error) == 0, f"Error widget pada halaman {page_name}: {[e.value for e in at.error]}"

    # Uji perubahan langkah Grid Search di halaman Prediksi & simpan riwayat
    nav_radio = next(r for r in at.get("radio") if r.label == "Navigasi")
    nav_radio.set_value("Prediksi").run()
    assert not at.exception

    step_sel = next(s for s in at.get("selectbox") if s.label == "Langkah Grid Search")
    step_sel.set_value(0.05).run()
    gs_btn = next(b for b in at.get("button") if "Grid Search" in b.label)
    gs_btn.click().run()
    assert not at.exception
    assert len(at.error) == 0

    # Buka halaman Riwayat, simpan kondisi sekarang, lalu klik Muat Ulang
    nav_radio = next(r for r in at.get("radio") if r.label == "Navigasi")
    nav_radio.set_value("Riwayat").run()
    assert not at.exception
    assert len(at.error) == 0

    save_btn = next(b for b in at.get("button") if "Simpan Kondisi" in b.label)
    save_btn.click().run()
    assert not at.exception
    assert len(at.error) == 0

    reload_btn = next(b for b in at.get("button") if b.label == "Muat Ulang")
    reload_btn.click().run()
    assert not at.exception, f"Exception saat klik Muat Ulang: {at.exception}"
    assert len(at.error) == 0
    assert at.session_state["active_page"] == "Prediksi"

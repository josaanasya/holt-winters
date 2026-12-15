(() => {
  const BULAN_SHORT = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"];
  const BULAN_FULL = [
    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember"
  ];
  const HISTORY_KEY = "hw_forecast_history_v1";

  const state = {
    page: "Dashboard",
    dates: [],
    values: [],
    labels: [],
    valueLabel: "Penumpang berangkat",
    unitLabel: "orang",
    datasetName: "Gorontalo (60 bln)",
    sourceNote: "Jumlah penumpang BERANGKAT di bandara Provinsi Gorontalo, Jan 2015 – Des 2019 (60 bulan), BPS / Portal Data Indonesia.",
    isSample: true,
    modelType: "additive",
    alphaAdd: 0.72,
    betaAdd: 0.01,
    gammaAdd: 0.99,
    alphaMul: 0.66,
    betaMul: 0.01,
    gammaMul: 0.99,
    seasonLength: 12,
    nTrain: 48,
    horizon: 12,
    gsStep: 0.01,
    gsResultAdd: null,
    gsResultMul: null,
    evalData: null,
    calcFilter: "Semua",
    calcPeriodT: 13,
    dataPanel: null, // 'import' | 'paste' | 'add' | null
    showAllRows: false,
    histSearch: "",
    histModelFilter: "Semua",
    loading: false,
    errorMsg: "",
  };

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmt(num, dec = 2) {
    if (num === null || num === undefined || Number.isNaN(Number(num))) return "-";
    const fixed = Number(num).toFixed(dec);
    const [intPart, decPart] = fixed.split(".");
    const intFmt = intPart.replace(/\B(?=(\d{3})+(?!\d))/g, ".");
    return dec > 0 ? `${intFmt},${decPart}` : intFmt;
  }

  function fmtSmart(num) {
    if (num === null || num === undefined || Number.isNaN(Number(num))) return "-";
    const n = Number(num);
    return Math.abs(n - Math.round(n)) < 1e-6 ? fmt(n, 0) : fmt(n, 2);
  }

  function fmtMonthShort(isoDate) {
    if (!isoDate) return "-";
    const [y, m] = isoDate.split("-").map(Number);
    return `${BULAN_SHORT[m - 1]} ${y}`;
  }

  function fmtMonthFull(isoDate) {
    if (!isoDate) return "-";
    const [y, m] = isoDate.split("-").map(Number);
    return `${BULAN_FULL[m - 1]} ${y}`;
  }

  function getActiveParams() {
    if (state.modelType === "multiplicative") {
      return { alpha: state.alphaMul, beta: state.betaMul, gamma: state.gammaMul };
    }
    return { alpha: state.alphaAdd, beta: state.betaAdd, gamma: state.gammaAdd };
  }

  function setActiveParams(a, b, g) {
    if (state.modelType === "multiplicative") {
      state.alphaMul = a; state.betaMul = b; state.gammaMul = g;
    } else {
      state.alphaAdd = a; state.betaAdd = b; state.gammaAdd = g;
    }
  }

  function showToast(msg) {
    const el = document.getElementById("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => el.classList.add("hidden"), 2600);
  }

  function setAlert(msg = "", type = "error") {
    const el = document.getElementById("global-alert");
    if (!msg) {
      el.className = "alert-box hidden";
      el.textContent = "";
      return;
    }
    el.className = `alert-box alert-${type}`;
    el.textContent = msg;
  }

  async function apiJson(url, method = "GET", body = null) {
    const opts = { method, headers: {} };
    if (body !== null) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    const res = await fetch(url, opts);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  async function downloadBinary(url, body, filename) {
    try {
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || "Gagal mengunduh file.");
      }
      const blob = await res.blob();
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(link.href);
    } catch (e) {
      setAlert(e.message, "error");
    }
  }

  function validateLocal() {
    const errors = [];
    const warnings = [];
    const n = state.dates.length;
    const L = state.seasonLength;

    if (n === 0) errors.push("Data masih kosong.");
    if (n < 2 * L) errors.push(`Jumlah data (${n} bulan) kurang dari minimal 2 × L = ${2 * L} bulan.`);

    const seen = new Set();
    let dup = false;
    let gapCount = 0;
    for (let i = 0; i < n; i++) {
      const ym = state.dates[i].slice(0, 7);
      if (seen.has(ym)) dup = true;
      seen.add(ym);
      if (i > 0) {
        const [y1, m1] = state.dates[i - 1].split("-").map(Number);
        const [y2, m2] = state.dates[i].split("-").map(Number);
        if ((y2 * 12 + m2) - (y1 * 12 + m1) !== 1) gapCount++;
      }
    }
    if (dup) errors.push("Terdapat bulan/tanggal duplikat pada data.");
    if (gapCount > 0) warnings.push(`Terdeteksi ${gapCount} celah antarbulan (selisih bukan 1 bulan).`);

    const hasNonPos = state.values.some((v) => Number(v) <= 0);
    if (hasNonPos) {
      warnings.push("Peringatan: terdapat nilai nol/negatif (≤ 0); tidak diperbolehkan untuk model Multiplikatif.");
    }
    return { ok: errors.length === 0, errors, warnings, canMultiplicative: !hasNonPos };
  }

  async function runEvaluate() {
    const val = validateLocal();
    if (!val.ok) {
      state.evalData = null;
      state.errorMsg = val.errors.join(" ");
      render();
      return;
    }
    if (!val.canMultiplicative && state.modelType === "multiplicative") {
      state.modelType = "additive";
    }
    const { alpha, beta, gamma } = getActiveParams();
    try {
      state.errorMsg = "";
      state.evalData = await apiJson("/api/evaluate", "POST", {
        dates: state.dates,
        values: state.values,
        labels: state.labels,
        value_label: state.valueLabel,
        n_train: state.nTrain,
        season_length: state.seasonLength,
        model_type: state.modelType,
        alpha,
        beta,
        gamma,
        horizon: state.horizon,
        alpha_add: state.alphaAdd,
        beta_add: state.betaAdd,
        gamma_add: state.gammaAdd,
        alpha_mul: state.alphaMul,
        beta_mul: state.betaMul,
        gamma_mul: state.gammaMul,
      });
      state.nTrain = state.evalData.n_train;
      if (state.calcPeriodT <= state.seasonLength || state.calcPeriodT > state.dates.length) {
        state.calcPeriodT = state.seasonLength + 1;
      }
    } catch (e) {
      state.errorMsg = e.message;
    }
    render();
  }

  async function runGridSearch() {
    const val = validateLocal();
    if (!val.ok) {
      setAlert(val.errors.join(" "), "error");
      return;
    }
    state.loading = true;
    render();
    try {
      const gs = await apiJson("/api/grid-search", "POST", {
        dates: state.dates,
        values: state.values,
        season_length: state.seasonLength,
        n_train: state.nTrain,
        model_type: state.modelType,
        step: state.gsStep,
      });
      if (state.modelType === "multiplicative") state.gsResultMul = gs;
      else state.gsResultAdd = gs;

      setActiveParams(gs.best_alpha, gs.best_beta, gs.best_gamma);
      state.loading = false;
      await runEvaluate();
      saveHistory("Grid Search");
      showToast(`Grid Search selesai (${fmt(gs.elapsed_seconds, 2)} dtk) & disimpan ke Riwayat.`);
    } catch (e) {
      state.loading = false;
      setAlert(e.message, "error");
      render();
    }
  }

  // ---- Riwayat (localStorage Track Record) ----
  function getHistoryList() {
    try {
      const raw = localStorage.getItem(HISTORY_KEY);
      return raw ? JSON.parse(raw) : [];
    } catch {
      return [];
    }
  }

  function setHistoryList(list) {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(list.slice(0, 100)));
  }

  function saveHistory(actionType) {
    if (!state.evalData) return;
    const ev = state.evalData;
    const list = getHistoryList();
    const now = new Date();
    const pad = (n) => String(n).padStart(2, "0");
    const ts = `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())} ${pad(now.getHours())}:${pad(now.getMinutes())}:${pad(now.getSeconds())}`;
    const { alpha, beta, gamma } = getActiveParams();
    const nextRow = ev.future[0] || null;
    const lewis = ev.test_metrics ? ev.test_metrics.lewis : ev.train_metrics.lewis;

    const entry = {
      id: Date.now(),
      created_at: ts,
      action_type: actionType,
      dataset_name: state.datasetName,
      value_label: state.valueLabel,
      unit_label: state.unitLabel,
      is_sample: state.isSample,
      model_type: state.modelType,
      alpha,
      beta,
      gamma,
      season_length: state.seasonLength,
      n_train: ev.n_train,
      n_test: ev.n_test,
      horizon: state.horizon,
      mse_train: ev.train_metrics.mse,
      mape_train: ev.train_metrics.mape,
      mse_test: ev.test_metrics ? ev.test_metrics.mse : null,
      mape_test: ev.test_metrics ? ev.test_metrics.mape : null,
      next_forecast: nextRow ? nextRow.ramalan : null,
      next_label: nextRow ? nextRow.bulan_tahun : "",
      lewis,
      dates: state.dates.slice(),
      values: state.values.slice(),
      labels: state.labels.slice(),
    };

    if (list.length > 0) {
      const top = list[0];
      const same =
        top.action_type === entry.action_type &&
        top.dataset_name === entry.dataset_name &&
        top.model_type === entry.model_type &&
        top.alpha === entry.alpha &&
        top.beta === entry.beta &&
        top.gamma === entry.gamma &&
        top.season_length === entry.season_length &&
        top.n_train === entry.n_train &&
        top.horizon === entry.horizon &&
        JSON.stringify(top.values) === JSON.stringify(entry.values);
      if (same) {
        top.created_at = ts;
        setHistoryList(list);
        return;
      }
    }
    list.unshift(entry);
    setHistoryList(list);
  }

  async function loadHistoryEntry(id) {
    const list = getHistoryList();
    const item = list.find((r) => r.id === id);
    if (!item) return;

    state.dates = item.dates.slice();
    state.values = item.values.slice();
    state.labels = (item.labels || []).slice();
    state.valueLabel = item.value_label;
    state.unitLabel = item.unit_label || "";
    state.datasetName = item.dataset_name;
    state.isSample = Boolean(item.is_sample);
    state.sourceNote = `Dimuat ulang dari riwayat (${item.created_at})`;
    state.seasonLength = item.season_length;
    state.nTrain = item.n_train;
    state.horizon = item.horizon;
    state.modelType = item.model_type;
    setActiveParams(item.alpha, item.beta, item.gamma);
    state.gsResultAdd = null;
    state.gsResultMul = null;
    state.page = "Prediksi";
    updateNavPills();
    await runEvaluate();
    showToast("Data & parameter riwayat berhasil dimuat ulang.");
  }

  // ---- Page Renderers ----
  function pageHeader(title, subtitle) {
    return `
      <div class="page-header">
        <div class="page-title">${esc(title)}</div>
        <div class="page-sub">${esc(subtitle)}</div>
      </div>
    `;
  }

  function kpiCard(label, value, unit, subHtml) {
    return `
      <div class="kpi-card">
        <div class="kpi-top">
          <span class="kpi-label">${esc(label)}</span>
          <span class="kpi-dot"></span>
        </div>
        <div class="kpi-value">${esc(value)}${unit ? ` <span class="kpi-unit">${esc(unit)}</span>` : ""}</div>
        <div class="kpi-sub">${subHtml}</div>
      </div>
    `;
  }

  function renderDashboard(main) {
    const modelLbl = state.modelType === "additive" ? "Aditif" : "Multiplikatif";
    const ev = state.evalData;
    let html = pageHeader("Dashboard Overview", `Peramalan ${state.valueLabel.toLowerCase()} · Holt-Winters ${modelLbl}`);

    if (!ev) {
      html += `<div class="alert-box alert-error">${esc(state.errorMsg || "Data belum valid. Perbaiki di tab Data.")}</div>`;
      main.innerHTML = html;
      return;
    }

    const n = state.values.length;
    const lastVal = state.values[n - 1];
    const prevVal = state.values[n - 2];
    const diffLast = lastVal - prevVal;
    const clsLast = diffLast >= 0 ? "text-green" : "text-pink";
    const arrLast = diffLast >= 0 ? "▲" : "▼";
    const prevM = BULAN_SHORT[Number(state.dates[n - 2].split("-")[1]) - 1];
    const subLast = `${fmtMonthShort(state.dates[n - 1])} · <span class="${clsLast}">${arrLast} ${fmtSmart(Math.abs(diffLast))} vs ${prevM}</span>`;

    const nextRow = ev.future[0];
    const diffFc = nextRow.ramalan - lastVal;
    const clsFc = diffFc >= 0 ? "text-green" : "text-pink";
    const arrFc = diffFc >= 0 ? "▲" : "▼";
    const lastM = BULAN_SHORT[Number(state.dates[n - 1].split("-")[1]) - 1];
    const subFc = `${fmtMonthFull(nextRow.tanggal)} · <span class="${clsFc}">${arrFc} ${fmtSmart(Math.abs(diffFc))} vs ${lastM}</span>`;

    const { alpha, beta, gamma } = getActiveParams();
    const subModel = `α ${fmt(alpha, 2)} · β ${fmt(beta, 2)} · γ ${fmt(gamma, 2)} · L ${ev.season_length}`;

    const mRef = ev.test_metrics || ev.train_metrics;
    const mTag = ev.test_metrics ? "MAPE uji" : "MAPE latih";
    const accStr = mRef.mape !== null ? `${fmt(Math.max(0, 100 - mRef.mape), 1)}%` : "-";
    const lCls = mRef.lewis === "Sangat baik" || mRef.lewis === "Baik" ? "text-green" : "text-amber";
    const subAcc = `${mTag} ${mRef.mape !== null ? fmt(mRef.mape, 2) + "%" : "-"} · <span class="${lCls}">${esc(mRef.lewis)}</span>`;

    html += `<div class="grid-4">
      ${kpiCard(`${state.valueLabel.split(" ")[0]} TERAKHIR`, fmtSmart(lastVal), state.unitLabel, subLast)}
      ${kpiCard("RAMALAN BULAN DEPAN", fmtSmart(nextRow.ramalan), state.unitLabel, subFc)}
      ${kpiCard("MODEL TERPILIH", modelLbl, "", subModel)}
      ${kpiCard("AKURASI PREDIKSI", accStr, "", subAcc)}
    </div>`;

    // Hitung ringkasan tahunan
    const byYear = {};
    const byMonthSum = Array(12).fill(0);
    const byMonthCnt = Array(12).fill(0);
    state.dates.forEach((d, i) => {
      const [yr, mo] = d.split("-").map(Number);
      if (!byYear[yr]) byYear[yr] = { total: 0, maxVal: -Infinity, maxMo: 1 };
      byYear[yr].total += state.values[i];
      if (state.values[i] > byYear[yr].maxVal) {
        byYear[yr].maxVal = state.values[i];
        byYear[yr].maxMo = mo;
      }
      byMonthSum[mo - 1] += state.values[i];
      byMonthCnt[mo - 1] += 1;
    });
    let peakMoIdx = 0;
    let peakMoAvg = -Infinity;
    for (let m = 0; m < 12; m++) {
      if (byMonthCnt[m] > 0 && byMonthSum[m] / byMonthCnt[m] > peakMoAvg) {
        peakMoAvg = byMonthSum[m] / byMonthCnt[m];
        peakMoIdx = m;
      }
    }

    const years = Object.keys(byYear).map(Number).sort((a, b) => a - b);
    let summaryRows = "";
    if (years.length >= 2) {
      const yPrev = years[years.length - 2];
      const yLast = years[years.length - 1];
      const totPrev = byYear[yPrev].total;
      const totLast = byYear[yLast].total;
      const pct = totPrev !== 0 ? ((totLast - totPrev) / totPrev) * 100 : 0;
      const pCls = pct >= 0 ? "text-green" : "text-pink";
      const pArr = pct >= 0 ? "▲" : "▼";
      const peakFull = BULAN_FULL[byYear[yLast].maxMo - 1];
      summaryRows = `
        <div class="kv-row"><span class="kv-key">Total ${yPrev}</span><span class="kv-val">${fmtSmart(totPrev)}</span></div>
        <div class="kv-row"><span class="kv-key">Total ${yLast}</span><span class="kv-val">${fmtSmart(totLast)}</span></div>
        <div class="kv-row"><span class="kv-key">Perubahan</span><span class="${pCls}">${pArr} ${fmt(Math.abs(pct), 1)}%</span></div>
        <div class="kv-row"><span class="kv-key">Bulan puncak ${yLast}</span><span class="kv-val">${peakFull} (${fmtSmart(byYear[yLast].maxVal)})</span></div>
      `;
    } else {
      const totAll = state.values.reduce((a, b) => a + b, 0);
      summaryRows = `<div class="kv-row"><span class="kv-key">Total periode</span><span class="kv-val">${fmtSmart(totAll)}</span></div>`;
    }

    const noteText = state.isSample
      ? "Tahun 2019 turun sekitar 24% dari 2018 (247.924 dibanding 327.925), sehingga error uji naik. Ini pergeseran level yang tidak bisa diprediksi model."
      : `Model ${modelLbl} dievaluasi pada ${ev.n_train} bulan latih dan ${ev.n_test} bulan uji dengan akurasi ${accStr} (${mRef.lewis}).`;

    const trStartY = state.dates[0].slice(0, 4);
    const trEndY = state.dates[ev.n_train - 1].slice(0, 4);
    const spanTxt = ev.n_test > 0
      ? `Data latih ${trStartY}–${trEndY} · Data uji ${state.dates[ev.n_train].slice(0, 4)}${state.dates[ev.n_train].slice(0, 4) !== state.dates[n - 1].slice(0, 4) ? "–" + state.dates[n - 1].slice(0, 4) : ""}`
      : `Data latih ${trStartY}–${trEndY}`;

    html += `
      <div class="grid-2-wide">
        <div class="card">
          <div class="card-title-row">
            <h3 class="card-title">Tren &amp; Prediksi (Holt-Winters)</h3>
            <span style="font-size:0.78rem;color:var(--muted);">${spanTxt}</span>
          </div>
          <div id="chart-dashboard" style="height:350px;"></div>
        </div>
        <div class="card">
          <div class="card-title-row">
            <h3 class="card-title">Ringkasan</h3>
            <span class="chip">Musim Puncak: ${BULAN_SHORT[peakMoIdx]}</span>
          </div>
          ${summaryRows}
          <div style="margin-top:0.85rem;font-weight:700;font-size:0.92rem;">Catatan Sistem</div>
          <div class="callout">${esc(noteText)}</div>
        </div>
      </div>
    `;
    main.innerHTML = html;

    // Render Plotly chart
    if (window.Plotly) {
      const L = ev.season_length;
      const xAll = ev.table.map((r) => r.tanggal);
      const yAll = ev.table.map((r) => r.y);
      const xFc = ev.table.slice(L).map((r) => r.tanggal);
      const yFc = ev.table.slice(L).map((r) => r.forecast);

      const shapes = [];
      if (ev.n_test > 0) {
        shapes.push({
          type: "rect", xref: "x", yref: "paper",
          x0: state.dates[ev.n_train], x1: state.dates[n - 1],
          y0: 0, y1: 1, fillcolor: "rgba(251, 207, 232, 0.38)", line: { width: 0 }, layer: "below",
        });
      }

      const traces = [
        { x: xAll, y: yAll, mode: "lines", name: "Aktual", line: { color: "#4B4549", width: 2.3 } },
        { x: xFc, y: yFc, mode: "lines", name: "Prediksi", line: { color: "#DB2777", width: 2.2, dash: "dash" } },
      ];
      if (ev.n_test > 0) {
        traces.push({
          x: [null], y: [null], mode: "markers",
          name: "Periode uji", marker: { size: 10, symbol: "square", color: "#DB2777" },
        });
      }
      Plotly.newPlot("chart-dashboard", traces, {
        margin: { l: 45, r: 16, t: 28, b: 36 },
        paper_bgcolor: "#FFFFFF",
        plot_bgcolor: "#FAFAFB",
        hovermode: "x unified",
        shapes,
        legend: { orientation: "h", y: 1.12, x: 0 },
        xaxis: { showgrid: false },
        yaxis: { gridcolor: "#EFECEE" },
      }, { responsive: true, displayModeBar: false });
    }
  }

  function renderData(main) {
    const val = validateLocal();
    const n = state.dates.length;
    const startLbl = n ? fmtMonthShort(state.dates[0]) : "-";
    const endLbl = n ? fmtMonthShort(state.dates[n - 1]) : "-";
    const nTrain = Math.min(state.nTrain, n);
    const nTest = Math.max(0, n - nTrain);
    const avg = n ? state.values.reduce((a, b) => a + b, 0) / n : 0;
    const minV = n ? Math.min(...state.values) : 0;
    const maxV = n ? Math.max(...state.values) : 0;

    let html = pageHeader("Data Deret Waktu", `Data bulanan ${state.valueLabel.toLowerCase()}, ${startLbl} – ${endLbl}`);
    html += `<div class="grid-3">
      ${kpiCard("JUMLAH DATA", String(n), "bulan", val.ok ? "<span class='text-green'>Valid</span> · tanpa bulan kosong" : "<span class='text-red'>Perlu perbaikan</span>")}
      ${kpiCard("PERIODE", `${startLbl} – ${endLbl}`, "", `Latih ${nTrain} bulan · Uji ${nTest} bulan`)}
      ${kpiCard("RATA-RATA PER BULAN", fmtSmart(avg), state.unitLabel, `Min ${fmtSmart(minV)} · Maks ${fmtSmart(maxV)}`)}
    </div>`;

    val.errors.forEach((e) => { html += `<div class="alert-box alert-error">${esc(e)}</div>`; });
    val.warnings.forEach((w) => { html += `<div class="alert-box alert-warn">${esc(w)}</div>`; });

    let panelHtml = "";
    if (state.dataPanel === "import") {
      panelHtml = `
        <div style="border-top:1px solid var(--border);padding-top:0.85rem;margin-top:0.75rem;">
          <div class="grid-2">
            <div class="form-group">
              <label class="form-label">Pilih file .csv atau .xlsx</label>
              <input type="file" id="file-upload-input" accept=".csv,.xlsx" class="input" />
            </div>
            <div class="form-group">
              <label class="form-label">Nama variabel &amp; satuan</label>
              <div style="display:flex;gap:0.5rem;">
                <input type="text" id="upload-var-lbl" class="input" placeholder="Mis. Penjualan" value="Data Unggahan" />
                <input type="text" id="upload-unit-lbl" class="input" placeholder="Satuan" value="" style="max-width:110px;" />
              </div>
            </div>
          </div>
          <button class="btn btn-primary" id="btn-do-upload">Terapkan File</button>
        </div>
      `;
    } else if (state.dataPanel === "paste") {
      panelHtml = `
        <div style="border-top:1px solid var(--border);padding-top:0.85rem;margin-top:0.75rem;">
          <div class="grid-4">
            <div class="form-group"><label class="form-label">Tahun mulai</label><input type="number" id="paste-year" class="input" value="2022" /></div>
            <div class="form-group"><label class="form-label">Bulan mulai (1–12)</label><input type="number" id="paste-month" class="input" min="1" max="12" value="1" /></div>
            <div class="form-group"><label class="form-label">Nama data</label><input type="text" id="paste-lbl" class="input" value="Data Sendiri" /></div>
            <div class="form-group"><label class="form-label">Satuan</label><input type="text" id="paste-unit" class="input" value="unit" /></div>
          </div>
          <div class="form-group">
            <label class="form-label">Tempel daftar angka (pisahkan baris/spasi/koma) atau format YYYY-MM-DD,nilai</label>
            <textarea id="paste-text" class="textarea" rows="4" placeholder="120&#10;135&#10;140..."></textarea>
          </div>
          <button class="btn btn-primary" id="btn-do-paste">Simpan Data Tempelan</button>
        </div>
      `;
    } else if (state.dataPanel === "add") {
      let nextDate = "2024-01-01";
      if (n > 0) {
        const [y, m] = state.dates[n - 1].split("-").map(Number);
        const ny = m === 12 ? y + 1 : y;
        const nm = m === 12 ? 1 : m + 1;
        nextDate = `${ny}-${String(nm).padStart(2, "0")}-01`;
      }
      panelHtml = `
        <div style="border-top:1px solid var(--border);padding-top:0.85rem;margin-top:0.75rem;">
          <div class="grid-3">
            <div class="form-group"><label class="form-label">Bulan (YYYY-MM-DD)</label><input type="date" id="add-date" class="input" value="${nextDate}" /></div>
            <div class="form-group"><label class="form-label">Keterangan</label><input type="text" id="add-label" class="input" value="${esc(state.valueLabel)}" /></div>
            <div class="form-group"><label class="form-label">Nilai</label><input type="number" id="add-val" class="input" value="0" step="any" /></div>
          </div>
          <button class="btn btn-primary" id="btn-do-add">Simpan Baris</button>
        </div>
      `;
    }

    const indices = [];
    for (let i = n - 1; i >= 0; i--) indices.push(i);
    const vis = state.showAllRows ? indices : indices.slice(0, 12);

    const rowsHtml = vis.map((idx) => {
      const peran = idx >= nTrain ? `<span class="chip">Uji</span>` : `<span class="chip-grey">Latih</span>`;
      return `
        <tr>
          <td>${fmtMonthShort(state.dates[idx])}</td>
          <td>${esc(state.labels[idx] || state.valueLabel)}</td>
          <td class="td-num">
            <input type="number" step="any" class="input row-val-edit" data-idx="${idx}" value="${state.values[idx]}" style="max-width:130px;text-align:right;padding:0.28rem 0.5rem;" />
          </td>
          <td>${peran}</td>
          <td><button class="btn btn-sm row-del-btn" data-idx="${idx}" title="Hapus baris">🗑️</button></td>
        </tr>
      `;
    }).join("");

    html += `
      <div class="card">
        <div class="card-title-row">
          <h3 class="card-title">Tabel Data</h3>
          <div style="display:flex;gap:0.45rem;flex-wrap:wrap;">
            <button class="btn btn-sm" id="btn-tog-import">⬆ Impor Excel/CSV</button>
            <button class="btn btn-sm" id="btn-tog-paste">📋 Tempel Data</button>
            <button class="btn btn-sm" id="btn-use-sample">Pakai Data Contoh</button>
            <button class="btn btn-sm btn-primary" id="btn-tog-add">+ Tambah Data</button>
          </div>
        </div>
        ${panelHtml}
        <div class="table-wrap" style="margin-top:0.75rem;">
          <table class="hw-table">
            <thead>
              <tr>
                <th>Bulan</th>
                <th>Keterangan</th>
                <th class="td-num">Jumlah (${esc(state.unitLabel || "nilai")})</th>
                <th>Peran</th>
                <th>Aksi</th>
              </tr>
            </thead>
            <tbody>${rowsHtml}</tbody>
          </table>
        </div>
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-top:0.65rem;">
          <span style="font-size:0.78rem;color:var(--muted);">Menampilkan ${vis.length} dari ${n} data terbaru · Ubah angka langsung di tabel atau hapus baris.</span>
          <div style="display:flex;gap:0.45rem;">
            ${n > 12 ? `<button class="btn btn-sm" id="btn-tog-all-rows">${state.showAllRows ? "Ringkas 12 Terbaru" : `Lihat Semua (${n})`}</button>` : ""}
          </div>
        </div>
      </div>
    `;

    main.innerHTML = html;

    // Bind events
    document.getElementById("btn-tog-import").onclick = () => { state.dataPanel = state.dataPanel === "import" ? null : "import"; render(); };
    document.getElementById("btn-tog-paste").onclick = () => { state.dataPanel = state.dataPanel === "paste" ? null : "paste"; render(); };
    document.getElementById("btn-tog-add").onclick = () => { state.dataPanel = state.dataPanel === "add" ? null : "add"; render(); };
    document.getElementById("btn-use-sample").onclick = async () => {
      const s = await apiJson("/api/sample");
      state.dates = s.dates; state.values = s.values; state.labels = s.labels;
      state.valueLabel = s.value_label; state.unitLabel = s.unit_label;
      state.datasetName = s.dataset_name; state.isSample = true;
      state.seasonLength = 12; state.nTrain = 48;
      state.alphaAdd = 0.72; state.betaAdd = 0.01; state.gammaAdd = 0.99;
      state.alphaMul = 0.66; state.betaMul = 0.01; state.gammaMul = 0.99;
      state.gsResultAdd = null; state.gsResultMul = null; state.dataPanel = null;
      await runEvaluate();
      showToast("Data contoh Gorontalo dimuat.");
    };

    const togAll = document.getElementById("btn-tog-all-rows");
    if (togAll) togAll.onclick = () => { state.showAllRows = !state.showAllRows; render(); };

    document.querySelectorAll(".row-val-edit").forEach((inp) => {
      inp.onchange = async (e) => {
        const idx = Number(e.target.dataset.idx);
        const nv = Number(e.target.value);
        if (!Number.isNaN(nv)) {
          state.values[idx] = nv;
          state.isSample = false;
          state.gsResultAdd = null; state.gsResultMul = null;
          await runEvaluate();
          saveHistory("Input Data");
        }
      };
    });

    document.querySelectorAll(".row-del-btn").forEach((btn) => {
      btn.onclick = async (e) => {
        if (state.dates.length <= 2) {
          setAlert("Minimal sisakan 2 baris atau impor data baru.", "warn");
          return;
        }
        const idx = Number(e.currentTarget.dataset.idx);
        state.dates.splice(idx, 1);
        state.values.splice(idx, 1);
        state.labels.splice(idx, 1);
        state.isSample = false;
        if (state.nTrain >= state.dates.length) state.nTrain = Math.max(2 * state.seasonLength, state.dates.length);
        state.gsResultAdd = null; state.gsResultMul = null;
        await runEvaluate();
      };
    });

    const btnUpload = document.getElementById("btn-do-upload");
    if (btnUpload) {
      btnUpload.onclick = async () => {
        const fileInp = document.getElementById("file-upload-input");
        const file = fileInp.files[0];
        if (!file) { setAlert("Pilih file CSV atau XLSX terlebih dahulu.", "warn"); return; }
        const reader = new FileReader();
        reader.onload = async () => {
          try {
            const b64 = String(reader.result).split(",")[1];
            const parsed = await apiJson("/api/parse-file", "POST", { filename: file.name, content_base64: b64 });
            const lbl = document.getElementById("upload-var-lbl").value.trim() || parsed.val_col || "Nilai";
            const unit = document.getElementById("upload-unit-lbl").value.trim();
            state.dates = parsed.dates;
            state.values = parsed.values;
            state.labels = parsed.dates.map(() => lbl);
            state.valueLabel = lbl;
            state.unitLabel = unit;
            state.datasetName = `${lbl} (${parsed.dates.length} bln)`;
            state.sourceNote = `File unggahan: ${file.name}`;
            state.isSample = false;
            state.nTrain = parsed.dates.length >= 2 * state.seasonLength + 1
              ? Math.max(2 * state.seasonLength, Math.round(0.8 * parsed.dates.length))
              : parsed.dates.length;
            state.gsResultAdd = null; state.gsResultMul = null; state.dataPanel = null;
            setAlert("");
            await runEvaluate();
            saveHistory("Input Data");
            showToast(`Berhasil mengimpor ${parsed.dates.length} baris dari ${file.name}.`);
          } catch (err) {
            setAlert(err.message, "error");
          }
        };
        reader.readAsDataURL(file);
      };
    }

    const btnPaste = document.getElementById("btn-do-paste");
    if (btnPaste) {
      btnPaste.onclick = async () => {
        try {
          const txt = document.getElementById("paste-text").value.trim();
          const sy = Number(document.getElementById("paste-year").value);
          const sm = Number(document.getElementById("paste-month").value);
          const lbl = document.getElementById("paste-lbl").value.trim() || "Data Sendiri";
          const unit = document.getElementById("paste-unit").value.trim();
          if (!txt) throw new Error("Teks input masih kosong.");

          const lines = txt.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
          const newDates = [];
          const newVals = [];
          if (lines[0].includes(",") || lines[0].includes(";") || lines[0].includes("\t")) {
            for (const ln of lines) {
              const parts = ln.replace(/[;\t]/g, ",").split(",").map((s) => s.trim()).filter(Boolean);
              if (parts.length < 2) throw new Error(`Baris tidak lengkap: ${ln}`);
              const dt = new Date(parts[0]);
              const v = Number(parts[1]);
              if (Number.isNaN(dt.getTime()) || Number.isNaN(v)) throw new Error(`Format salah di baris: ${ln}`);
              newDates.push(dt.toISOString().slice(0, 10));
              newVals.push(v);
            }
          } else {
            const toks = txt.replace(/[,;]/g, " ").split(/\s+/).filter(Boolean);
            toks.forEach((tok, idx) => {
              const v = Number(tok);
              if (Number.isNaN(v)) throw new Error(`Angka tidak valid: ${tok}`);
              const totalM = (sy * 12 + (sm - 1)) + idx;
              const yr = Math.floor(totalM / 12);
              const mo = (totalM % 12) + 1;
              newDates.push(`${yr}-${String(mo).padStart(2, "0")}-01`);
              newVals.push(v);
            });
          }
          state.dates = newDates; state.values = newVals; state.labels = newDates.map(() => lbl);
          state.valueLabel = lbl; state.unitLabel = unit;
          state.datasetName = `${lbl} (${newDates.length} bln)`;
          state.sourceNote = "Input manual pengguna";
          state.isSample = false;
          state.nTrain = newDates.length >= 2 * state.seasonLength + 1
            ? Math.max(2 * state.seasonLength, Math.round(0.8 * newDates.length))
            : newDates.length;
          state.gsResultAdd = null; state.gsResultMul = null; state.dataPanel = null;
          setAlert("");
          await runEvaluate();
          saveHistory("Input Data");
          showToast(`Berhasil menyimpan ${newDates.length} bulan data.`);
        } catch (err) {
          setAlert(err.message, "error");
        }
      };
    }

    const btnAdd = document.getElementById("btn-do-add");
    if (btnAdd) {
      btnAdd.onclick = async () => {
        const dtVal = document.getElementById("add-date").value;
        const lblVal = document.getElementById("add-label").value.trim() || state.valueLabel;
        const numVal = Number(document.getElementById("add-val").value);
        if (!dtVal || Number.isNaN(numVal)) {
          setAlert("Isi tanggal dan angka yang valid.", "warn");
          return;
        }
        const pairs = state.dates.map((d, i) => ({ d, v: state.values[i], l: state.labels[i] || state.valueLabel }));
        pairs.push({ d: dtVal, v: numVal, l: lblVal });
        pairs.sort((a, b) => a.d.localeCompare(b.d));
        state.dates = pairs.map((p) => p.d);
        state.values = pairs.map((p) => p.v);
        state.labels = pairs.map((p) => p.l);
        state.isSample = false; state.dataPanel = null;
        state.gsResultAdd = null; state.gsResultMul = null;
        await runEvaluate();
        saveHistory("Input Data");
        showToast("Baris baru ditambahkan.");
      };
    }
  }

  function renderPrediksi(main) {
    const val = validateLocal();
    let html = pageHeader(`Prediksi ${state.valueLabel.split(" ")[0]} (Holt-Winters)`, "Atur parameter lalu tekan Proses Prediksi");
    if (!val.ok || !state.evalData) {
      html += `<div class="alert-box alert-error">${esc(state.errorMsg || val.errors.join(" "))}</div>`;
      main.innerHTML = html;
      return;
    }

    const ev = state.evalData;
    const nTotal = ev.n_total;
    const minTrain = 2 * state.seasonLength;
    const maxTest = Math.max(0, nTotal - minTrain);
    const nTest = ev.n_test;
    const { alpha, beta, gamma } = getActiveParams();
    const nextRow = ev.future[0];
    const mShow = ev.test_metrics || ev.train_metrics;
    const mTag = ev.test_metrics ? "uji" : "latih";

    html += `
      <div class="grid-pred">
        <div>
          <div class="card">
            <h3 class="card-title" style="margin-bottom:0.8rem;">Parameter Prediksi</h3>
            <div class="form-group">
              <label class="form-label">Jenis Model</label>
              <select id="pred-model" class="select">
                <option value="additive" ${state.modelType === "additive" ? "selected" : ""}>Aditif</option>
                ${val.canMultiplicative ? `<option value="multiplicative" ${state.modelType === "multiplicative" ? "selected" : ""}>Multiplikatif</option>` : ""}
              </select>
            </div>
            <div class="form-group">
              <label class="form-label"><span>Alpha (α) · level</span><span id="lbl-alpha">${fmt(alpha, 2)}</span></label>
              <input type="range" id="rng-alpha" min="0.01" max="0.99" step="0.01" value="${alpha}" />
            </div>
            <div class="form-group">
              <label class="form-label"><span>Beta (β) · tren</span><span id="lbl-beta">${fmt(beta, 2)}</span></label>
              <input type="range" id="rng-beta" min="0.01" max="0.99" step="0.01" value="${beta}" />
            </div>
            <div class="form-group">
              <label class="form-label"><span>Gamma (γ) · musiman</span><span id="lbl-gamma">${fmt(gamma, 2)}</span></label>
              <input type="range" id="rng-gamma" min="0.01" max="0.99" step="0.01" value="${gamma}" />
              <div style="font-size:0.74rem;color:var(--muted);margin-top:0.2rem;">Semakin mendekati 1, semakin responsif terhadap data terbaru.</div>
            </div>
            <div class="grid-2" style="gap:0.5rem;margin-bottom:0.6rem;">
              <div class="form-group" style="margin:0;">
                <label class="form-label">Musim (L)</label>
                <input type="number" id="inp-L" class="input" min="2" max="${Math.max(2, Math.floor(nTotal / 2))}" value="${state.seasonLength}" />
              </div>
              <div class="form-group" style="margin:0;">
                <label class="form-label">Horizon (bln)</label>
                <select id="sel-horizon" class="select">
                  ${[6, 12, 18, 24].map((h) => `<option value="${h}" ${state.horizon === h ? "selected" : ""}>${h} bulan</option>`).join("")}
                </select>
              </div>
            </div>
            ${maxTest > 0 ? `
              <div class="form-group">
                <label class="form-label"><span>Jumlah bulan data uji</span><span>${nTest} bln (Latih ${ev.n_train})</span></label>
                <input type="range" id="rng-ntest" min="1" max="${maxTest}" step="1" value="${Math.max(1, nTest)}" />
              </div>
            ` : ""}
            <button class="btn btn-primary btn-block" id="btn-process-pred" style="margin-bottom:0.55rem;">Proses Prediksi</button>
            <div style="display:flex;gap:0.45rem;align-items:center;">
              <select id="sel-gs-step" class="select" style="max-width:120px;">
                <option value="0.01" ${state.gsStep === 0.01 ? "selected" : ""}>0,01</option>
                <option value="0.02" ${state.gsStep === 0.02 ? "selected" : ""}>0,02</option>
                <option value="0.05" ${state.gsStep === 0.05 ? "selected" : ""}>0,05</option>
              </select>
              <button class="btn btn-block" id="btn-run-gs" ${state.loading ? "disabled" : ""}>${state.loading ? "Mencari..." : "Cari Parameter Terbaik"}</button>
            </div>
          </div>

          <div class="card big-fc-box">
            <div style="font-size:0.75rem;font-weight:600;letter-spacing:0.05em;color:var(--muted);text-transform:uppercase;">
              RAMALAN ${esc(nextRow.bulan_tahun).toUpperCase()}
            </div>
            <div class="big-fc-num">${fmtSmart(nextRow.ramalan)}</div>
            <div style="font-size:0.82rem;color:var(--muted);">${esc(state.valueLabel.toLowerCase())}</div>
          </div>
        </div>

        <div>
          <div class="card">
            <div class="card-title-row">
              <h3 class="card-title">Grafik Perbandingan Aktual vs Prediksi (+${ev.horizon} bulan ke depan)</h3>
            </div>
            <div id="chart-prediksi" style="height:335px;"></div>
          </div>

          <div class="grid-2">
            <div class="card">
              <h3 class="card-title" style="margin-bottom:0.5rem;">Akurasi Metode</h3>
              <div class="kv-row"><span class="kv-key">MSE ${mTag}</span><span class="kv-val">${fmt(mShow.mse, 0)}</span></div>
              <div class="kv-row"><span class="kv-key">RMSE ${mTag}</span><span class="kv-val">${fmt(mShow.rmse, 0)}</span></div>
              <div class="kv-row"><span class="kv-key">MAE ${mTag}</span><span class="kv-val">${fmt(mShow.mae, 0)}</span></div>
              <div class="kv-row"><span class="kv-key">MAPE ${mTag}</span><span class="kv-val">${mShow.mape !== null ? fmt(mShow.mape, 2) + "%" : "-"}</span></div>
              <div class="kv-row"><span class="kv-key">Kriteria Lewis</span><span class="kv-val">${esc(mShow.lewis)}</span></div>
              ${ev.naive_metrics ? `<div class="kv-row"><span class="kv-key">Naif musiman (MAPE)</span><span class="kv-val">${fmt(ev.naive_metrics.mape, 2)}%</span></div>` : ""}
            </div>

            <div class="card">
              <div class="card-title-row">
                <h3 class="card-title">Ramalan ${ev.future.length} Bulan ke Depan</h3>
              </div>
              <div class="table-wrap" style="max-height:245px;overflow-y:auto;">
                <table class="hw-table">
                  <thead><tr><th>Bulan</th><th class="td-num">Ramalan (${esc(state.unitLabel || "nilai")})</th></tr></thead>
                  <tbody>
                    ${ev.future.map((r) => `<tr><td>${esc(r.bulan_tahun)}</td><td class="td-num">${fmtSmart(r.ramalan)}</td></tr>`).join("")}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      </div>
    `;
    main.innerHTML = html;

    if (window.Plotly) {
      const L = ev.season_length;
      const xAll = ev.table.map((r) => r.tanggal);
      const yAll = ev.table.map((r) => r.y);
      const xFc = ev.table.slice(L).map((r) => r.tanggal);
      const yFc = ev.table.slice(L).map((r) => r.forecast);
      const connX = [state.dates[nTotal - 1], ...ev.future.map((r) => r.tanggal)];
      const connY = [state.values[nTotal - 1], ...ev.future.map((r) => r.ramalan)];
      const futYear = ev.future[0].tahun;

      const shapes = [];
      if (nTest > 0) {
        shapes.push({
          type: "rect", xref: "x", yref: "paper",
          x0: state.dates[ev.n_train], x1: state.dates[nTotal - 1],
          y0: 0, y1: 1, fillcolor: "rgba(251, 207, 232, 0.38)", line: { width: 0 }, layer: "below",
        });
      }
      Plotly.newPlot("chart-prediksi", [
        { x: xAll, y: yAll, mode: "lines", name: "Aktual", line: { color: "#4B4549", width: 2.3 } },
        { x: xFc, y: yFc, mode: "lines", name: "Prediksi", line: { color: "#DB2777", width: 2.2, dash: "dash" } },
        { x: connX, y: connY, mode: "lines", name: `Ramalan ${futYear}`, line: { color: "#EC4899", width: 2.6 } },
      ], {
        margin: { l: 45, r: 16, t: 28, b: 36 },
        paper_bgcolor: "#FFFFFF",
        plot_bgcolor: "#FAFAFB",
        hovermode: "x unified",
        shapes,
        legend: { orientation: "h", y: 1.12, x: 0 },
        xaxis: { showgrid: false },
        yaxis: { gridcolor: "#EFECEE" },
      }, { responsive: true, displayModeBar: false });
    }

    // Bind controls
    document.getElementById("pred-model").onchange = async (e) => { state.modelType = e.target.value; await runEvaluate(); };
    const bindSlider = (id, lblId, setter) => {
      const el = document.getElementById(id);
      el.oninput = (e) => { document.getElementById(lblId).textContent = fmt(Number(e.target.value), 2); };
      el.onchange = async (e) => { setter(Number(e.target.value)); await runEvaluate(); };
    };
    bindSlider("rng-alpha", "lbl-alpha", (v) => { if (state.modelType === "multiplicative") state.alphaMul = v; else state.alphaAdd = v; });
    bindSlider("rng-beta", "lbl-beta", (v) => { if (state.modelType === "multiplicative") state.betaMul = v; else state.betaAdd = v; });
    bindSlider("rng-gamma", "lbl-gamma", (v) => { if (state.modelType === "multiplicative") state.gammaMul = v; else state.gammaAdd = v; });

    document.getElementById("inp-L").onchange = async (e) => {
      const newL = Math.max(2, Math.min(Math.floor(nTotal / 2), Number(e.target.value)));
      state.seasonLength = newL;
      state.nTrain = Math.max(2 * newL, Math.min(state.nTrain, nTotal));
      state.gsResultAdd = null; state.gsResultMul = null;
      await runEvaluate();
    };
    document.getElementById("sel-horizon").onchange = async (e) => { state.horizon = Number(e.target.value); await runEvaluate(); };
    const rngTest = document.getElementById("rng-ntest");
    if (rngTest) {
      rngTest.onchange = async (e) => {
        state.nTrain = nTotal - Number(e.target.value);
        state.gsResultAdd = null; state.gsResultMul = null;
        await runEvaluate();
      };
    }
    document.getElementById("sel-gs-step").onchange = (e) => { state.gsStep = Number(e.target.value); };
    document.getElementById("btn-process-pred").onclick = async () => {
      await runEvaluate();
      saveHistory("Prediksi HW");
      showToast("Hasil prediksi disimpan ke Riwayat.");
    };
    document.getElementById("btn-run-gs").onclick = runGridSearch;
  }

  function renderPerhitungan(main) {
    const ev = state.evalData;
    const isAdd = state.modelType === "additive";
    const modelLbl = isAdd ? "Aditif" : "Multiplikatif";
    const { alpha, beta, gamma } = getActiveParams();

    let html = pageHeader(
      "Perhitungan Langkah demi Langkah",
      `Model Holt-Winters ${modelLbl} · α ${fmt(alpha, 2)} · β ${fmt(beta, 2)} · γ ${fmt(gamma, 2)} · L ${state.seasonLength}`
    );
    if (!ev) {
      html += `<div class="alert-box alert-error">${esc(state.errorMsg || "Data belum valid.")}</div>`;
      main.innerHTML = html;
      return;
    }

    const L = ev.season_length;
    const sChips = ev.init.s_init.map((sv, i) => {
      const mIdx = Number(state.dates[i].split("-")[1]) - 1;
      return `<span class="chip">${BULAN_SHORT[mIdx]} ${isAdd ? fmtSmart(sv) : fmt(sv, 4)}</span>`;
    }).join("");

    const filteredRows = ev.table.filter((r) => {
      if (state.calcFilter === "Inisialisasi") return r.keterangan.includes("Inisialisasi");
      if (state.calcFilter === "Latih") return r.keterangan.includes("latih");
      if (state.calcFilter === "Uji") return r.keterangan.includes("uji");
      return true;
    });

    const sDec = isAdd ? 2 : 4;
    const tbody = filteredRows.map((r) => {
      const cls = r.keterangan.includes("Inisialisasi") ? "row-init" : (r.keterangan.includes("uji") ? "row-test" : "row-train");
      return `
        <tr class="${cls}">
          <td>${r.tahun ?? ""}</td>
          <td>${esc(r.bulan)}</td>
          <td class="td-num">${fmtSmart(r.y)}</td>
          <td class="td-num">${r.periode}</td>
          <td class="td-num">${r.selisih !== null ? fmtSmart(r.selisih) : ""}</td>
          <td class="td-num">${r.at !== null ? fmt(r.at, 2) : ""}</td>
          <td class="td-num">${r.tt !== null ? fmt(r.tt, 2) : ""}</td>
          <td class="td-num">${r.st !== null ? fmt(r.st, sDec) : ""}</td>
          <td class="td-num">${r.forecast !== null ? fmt(r.forecast, 2) : ""}</td>
          <td class="td-num">${r.error !== null ? fmt(r.error, 2) : ""}</td>
          <td class="td-num">${r.abs_error !== null ? fmt(r.abs_error, 2) : ""}</td>
          <td class="td-num">${r.error2 !== null ? fmt(r.error2, 0) : ""}</td>
          <td class="td-num">${r.ape !== null ? fmt(r.ape, 2) : ""}</td>
          <td class="td-num">${r.m ?? ""}</td>
        </tr>
      `;
    }).join("");

    html += `
      <div class="grid-2">
        <div class="card">
          <h3 class="card-title" style="margin-bottom:0.55rem;">Rumus (${modelLbl})</h3>
          <div id="katex-box" class="callout" style="background:#FAF7F8;border-color:var(--border);"></div>
          <div style="font-weight:700;font-size:0.93rem;margin:0.85rem 0 0.35rem;">Nilai Awal (musim pertama)</div>
          <div>
            <span class="chip">A<sub>${L}</sub> = ${fmtSmart(ev.init.a_init)}</span>
            <span class="chip">T<sub>${L}</sub> = ${fmt(ev.init.t_init, 2)}</span>
          </div>
          <div style="font-size:0.76rem;color:var(--muted);margin:0.35rem 0 0.25rem;">Musiman awal S<sub>i</sub> = ${isAdd ? `Y<sub>i</sub> − A<sub>${L}</sub>` : `Y<sub>i</sub> / A<sub>${L}</sub>`}</div>
          <div>${sChips}</div>
        </div>

        <div class="card">
          <h3 class="card-title" style="margin-bottom:0.4rem;">Contoh Hitungan Satu Baris</h3>
          <div class="form-group">
            <label class="form-label"><span>Pilih periode t</span><span id="lbl-calc-t">${state.calcPeriodT} (${fmtMonthShort(state.dates[state.calcPeriodT - 1])})</span></label>
            <input type="range" id="rng-calc-t" min="${L + 1}" max="${ev.n_total}" step="1" value="${state.calcPeriodT}" />
          </div>
          <div id="one-row-box" class="callout"></div>
        </div>
      </div>

      <div class="card">
        <div class="card-title-row">
          <h3 class="card-title">Tabel Pemulusan</h3>
          <div class="seg-group">
            ${["Semua", "Inisialisasi", "Latih", "Uji"].map((f) => `<button class="seg-btn ${state.calcFilter === f ? "active" : ""}" data-flt="${f}">${f}</button>`).join("")}
          </div>
        </div>
        <div class="table-wrap" style="max-height:430px;overflow:auto;">
          <table class="hw-table">
            <thead>
              <tr>
                <th>Tahun</th><th>Bulan</th><th class="td-num">Y</th><th class="td-num">Periode</th>
                <th class="td-num">Y(L+t)-Y(t)</th><th class="td-num">A (level)</th><th class="td-num">T (tren)</th>
                <th class="td-num">S (musiman)</th><th class="td-num">Forecast</th><th class="td-num">Error</th>
                <th class="td-num">ABS Error</th><th class="td-num">Error²</th><th class="td-num">APE (%)</th><th class="td-num">m</th>
              </tr>
            </thead>
            <tbody>${tbody}</tbody>
          </table>
        </div>
      </div>
    `;
    main.innerHTML = html;

    if (window.katex) {
      const tex = isAdd
        ? String.raw`\begin{aligned} F_t &= A_{t-1} + T_{t-1} + S_{t-L} \\ A_t &= \alpha(Y_t - S_{t-L}) + (1-\alpha)(A_{t-1} + T_{t-1}) \\ T_t &= \beta(A_t - A_{t-1}) + (1-\beta)T_{t-1} \\ S_t &= \gamma(Y_t - A_t) + (1-\gamma)S_{t-L} \end{aligned}`
        : String.raw`\begin{aligned} F_t &= (A_{t-1} + T_{t-1}) \cdot S_{t-L} \\ A_t &= \alpha(Y_t / S_{t-L}) + (1-\alpha)(A_{t-1} + T_{t-1}) \\ T_t &= \beta(A_t - A_{t-1}) + (1-\beta)T_{t-1} \\ S_t &= \gamma(Y_t / A_t) + (1-\gamma)S_{t-L} \end{aligned}`;
      katex.render(tex, document.getElementById("katex-box"), { displayMode: true, throwOnError: false });
    }

    const renderOneRow = (t) => {
      const idx = t - 1;
      const r = ev.table[idx];
      const box = document.getElementById("one-row-box");
      document.getElementById("lbl-calc-t").textContent = `${t} (${fmtMonthShort(state.dates[idx])})`;
      if (t <= ev.n_train) {
        const rp = ev.table[idx - 1];
        const rs = ev.table[idx - L];
        const op1 = isAdd ? "−" : "÷";
        const op2 = isAdd ? "+" : "×";
        const sPrevStr = rs.st < 0 ? `(${fmt(rs.st, 2)})` : fmt(rs.st, isAdd ? 2 : 4);
        box.innerHTML = `
          <div><b>A<sub>${t}</sub></b> = ${fmt(alpha, 2)}×(${fmtSmart(r.y)} ${op1} ${sPrevStr}) + ${fmt(1 - alpha, 2)}×(${fmt(rp.at, 2)} + ${fmt(rp.tt, 2)}) = <b>${fmt(r.at, 2)}</b></div>
          <div style="margin-top:0.3rem;"><b>T<sub>${t}</sub></b> = ${fmt(beta, 2)}×(${fmt(r.at, 2)} − ${fmt(rp.at, 2)}) + ${fmt(1 - beta, 2)}×${fmt(rp.tt, 2)} = <b>${fmt(r.tt, 2)}</b></div>
          <div style="margin-top:0.3rem;"><b>S<sub>${t}</sub></b> = ${fmt(gamma, 2)}×(${fmtSmart(r.y)} ${op1} ${fmt(r.at, 2)}) + ${fmt(1 - gamma, 2)}×${sPrevStr} = <b>${fmt(r.st, isAdd ? 2 : 4)}</b></div>
          <div style="margin-top:0.3rem;"><b>F<sub>${t}</sub></b> = ${!isAdd ? "(" : ""}${fmt(rp.at, 2)} + ${fmt(rp.tt, 2)}${!isAdd ? ")" : ""} ${op2} ${sPrevStr} = <b>${fmt(r.forecast, 2)}</b> · Error = <b>${fmt(r.error, 2)}</b></div>
        `;
      } else {
        const mStep = r.m;
        const rn = ev.table[ev.n_train - 1];
        const sPeriod = ev.n_train - L + ((mStep - 1) % L) + 1;
        const rs = ev.table[sPeriod - 1];
        const op2 = isAdd ? "+" : "×";
        const sStr = rs.st < 0 ? `(${fmt(rs.st, 2)})` : fmt(rs.st, isAdd ? 2 : 4);
        box.innerHTML = `
          <div><b>Data Uji (m = ${mStep})</b> · Memakai A<sub>${ev.n_train}</sub>, T<sub>${ev.n_train}</sub>, dan S<sub>${sPeriod}</sub></div>
          <div style="margin-top:0.3rem;"><b>F<sub>${t}</sub></b> = ${!isAdd ? "(" : ""}${fmt(rn.at, 2)} + ${mStep}×${fmt(rn.tt, 2)}${!isAdd ? ")" : ""} ${op2} ${sStr} = <b>${fmt(r.forecast, 2)}</b></div>
          <div style="margin-top:0.3rem;"><b>Y<sub>${t}</sub></b> = ${fmtSmart(r.y)} · <b>Error</b> = <b>${fmt(r.error, 2)}</b> · <b>APE</b> = <b>${r.ape !== null ? fmt(r.ape, 2) + "%" : "-"}</b></div>
        `;
      }
    };

    renderOneRow(state.calcPeriodT);
    document.getElementById("rng-calc-t").oninput = (e) => {
      state.calcPeriodT = Number(e.target.value);
      renderOneRow(state.calcPeriodT);
    };
    document.querySelectorAll(".seg-btn").forEach((b) => {
      b.onclick = () => { state.calcFilter = b.dataset.flt; render(); };
    });
  }

  function renderEvaluasi(main) {
    const ev = state.evalData;
    let html = pageHeader("Evaluasi Model", "Perbandingan model pada data uji dan hasil grid search");
    if (!ev) {
      html += `<div class="alert-box alert-error">${esc(state.errorMsg || "Data belum valid.")}</div>`;
      main.innerHTML = html;
      return;
    }

    const compRows = ev.comparison.map((row) => {
      const tr = row.train;
      const te = row.test;
      const lewis = te ? te.lewis : tr.lewis;
      const lCls = lewis === "Sangat baik" || lewis === "Baik" ? "text-green" : (lewis === "Cukup" ? "text-amber" : "text-red");
      return `
        <tr class="${row.active ? "row-highlight" : ""}">
          <td>${esc(row.name)}</td>
          <td class="td-num">${tr ? fmt(tr.mse, 0) : "–"}</td>
          <td class="td-num">${tr && tr.mape !== null ? fmt(tr.mape, 2) + "%" : "–"}</td>
          <td class="td-num">${te ? fmt(te.mse, 0) : "–"}</td>
          <td class="td-num" style="font-weight:700;">${te && te.mape !== null ? fmt(te.mape, 2) + "%" : "–"}</td>
          <td><span class="${lCls}">${esc(lewis)}</span></td>
        </tr>
      `;
    }).join("");

    const gsRes = state.modelType === "multiplicative" ? state.gsResultMul : state.gsResultAdd;
    const gsRows = gsRes
      ? gsRes.top_results.map((r) => `
          <tr class="${r.rank === 1 ? "row-highlight" : ""}">
            <td>${r.rank}</td>
            <td>${fmt(r.alpha, 2)}</td>
            <td>${fmt(r.beta, 2)}</td>
            <td>${fmt(r.gamma, 2)}</td>
            <td class="td-num">${fmt(r.mse_train, 0)}</td>
            <td class="td-num">${r.mape_train !== null ? fmt(r.mape_train, 2) : "-"}</td>
            <td class="td-num">${r.mape_test !== null ? fmt(r.mape_test, 2) : "-"}</td>
          </tr>
        `).join("")
      : "";

    html += `
      <div class="card">
        <h3 class="card-title" style="margin-bottom:0.6rem;">Perbandingan Model</h3>
        <div class="table-wrap">
          <table class="hw-table">
            <thead>
              <tr><th>Model</th><th class="td-num">MSE latih</th><th class="td-num">MAPE latih</th><th class="td-num">MSE uji</th><th class="td-num">MAPE uji</th><th>Kriteria Lewis</th></tr>
            </thead>
            <tbody>${compRows}</tbody>
          </table>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <div class="card-title-row">
            <h3 class="card-title">Top 10 Grid Search (urut MSE latih)</h3>
            <button class="btn btn-sm" id="btn-eval-gs" ${state.loading ? "disabled" : ""}>${state.loading ? "Menghitung..." : "Hitung Top 10"}</button>
          </div>
          ${gsRes ? `
            <div class="table-wrap">
              <table class="hw-table">
                <thead><tr><th>#</th><th>α</th><th>β</th><th>γ</th><th class="td-num">MSE latih</th><th class="td-num">MAPE latih</th><th class="td-num">MAPE uji</th></tr></thead>
                <tbody>${gsRows}</tbody>
              </table>
            </div>
          ` : `<p style="font-size:0.84rem;color:var(--muted);">Tekan <b>Hitung Top 10</b> untuk melihat 10 kombinasi terbaik (langkah ${fmt(state.gsStep, 2)}).</p>`}
          <div class="callout"><b>⚠ Peringatan overfitting:</b> parameter terbaik di data latih belum tentu terbaik di data uji. Pilih parameter dari data latih saja.</div>
        </div>

        <div class="card">
          <h3 class="card-title" style="margin-bottom:0.4rem;">Residual (Error) ${ev.n_test > 0 ? "Data Uji" : "Data Latih"}</h3>
          <div id="chart-residual" style="height:300px;"></div>
          <div class="callout">
            ${state.isSample
              ? "Batang abu = ramalan lebih tinggi dari aktual, batang pink = lebih rendah. Error terbesar di Okt–Des 2019 karena penumpang turun sekitar 24% dari 2018."
              : "Batang abu = ramalan lebih tinggi dari aktual (error negatif), batang pink = ramalan lebih rendah dari aktual (error positif)."}
          </div>
        </div>
      </div>
    `;
    main.innerHTML = html;

    document.getElementById("btn-eval-gs").onclick = runGridSearch;

    if (window.Plotly) {
      const segRows = ev.n_test > 0 ? ev.table.slice(ev.n_train) : ev.table.slice(ev.season_length);
      const xLbls = segRows.map((r) => ev.n_test > 0 ? r.bulan : fmtMonthShort(r.tanggal));
      const yErr = segRows.map((r) => r.error);
      const colors = yErr.map((v) => (v >= 0 ? "#DB2777" : "#9CA3AF"));
      Plotly.newPlot("chart-residual", [{
        x: xLbls, y: yErr, type: "bar", marker: { color: colors },
      }], {
        margin: { l: 48, r: 14, t: 16, b: 36 },
        paper_bgcolor: "#FFFFFF",
        plot_bgcolor: "#FFFFFF",
        yaxis: { gridcolor: "#F3F0F1", zeroline: true, zerolinecolor: "#6B7280" },
        xaxis: { showgrid: false },
      }, { responsive: true, displayModeBar: false });
    }
  }

  function renderRiwayat(main) {
    const all = getHistoryList();
    let html = pageHeader("Riwayat Analisis", "Track record dataset, parameter, dan hasil peramalan yang pernah dijalankan");

    let bestMape = null;
    let bestDs = "-";
    for (const r of all) {
      if (r.mape_test !== null && (bestMape === null || r.mape_test < bestMape)) {
        bestMape = r.mape_test;
        bestDs = r.dataset_name;
      }
    }

    html += `
      <div class="grid-3" style="margin-bottom:0.75rem;">
        <div class="form-group" style="margin:0;"><input type="text" id="hist-search" class="input" placeholder="Cari dataset, aksi, atau kategori..." value="${esc(state.histSearch)}" /></div>
        <div class="form-group" style="margin:0;">
          <select id="hist-model" class="select">
            <option value="Semua" ${state.histModelFilter === "Semua" ? "selected" : ""}>Semua Model</option>
            <option value="Aditif" ${state.histModelFilter === "Aditif" ? "selected" : ""}>Aditif</option>
            <option value="Multiplikatif" ${state.histModelFilter === "Multiplikatif" ? "selected" : ""}>Multiplikatif</option>
          </select>
        </div>
        <button class="btn btn-primary btn-block" id="btn-save-now">＋ Simpan Kondisi Sekarang</button>
      </div>

      <div class="grid-3">
        ${kpiCard("TOTAL RIWAYAT", String(all.length), "catatan", "Tersimpan otomatis di browser Anda")}
        ${kpiCard("TERAKHIR DISIMPAN", all.length ? all[0].created_at.slice(0, 16) : "-", "", all.length ? all[0].action_type : "Belum ada aktivitas")}
        ${kpiCard("MAPE UJI TERBAIK", bestMape !== null ? fmt(bestMape, 2) + "%" : "-", "", bestDs)}
      </div>
    `;

    const q = state.histSearch.trim().toLowerCase();
    const filtered = all.filter((r) => {
      if (state.histModelFilter === "Aditif" && r.model_type !== "additive") return false;
      if (state.histModelFilter === "Multiplikatif" && r.model_type !== "multiplicative") return false;
      if (q) {
        const hay = `${r.dataset_name} ${r.action_type} ${r.lewis} ${r.value_label}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    const itemsHtml = filtered.length
      ? filtered.map((item) => {
          const mLbl = item.model_type === "additive" ? "Aditif" : "Multiplikatif";
          const mapeStr = item.mape_test !== null ? `MAPE uji ${fmt(item.mape_test, 2)}%` : `MAPE latih ${fmt(item.mape_train, 2)}%`;
          const fcStr = item.next_forecast !== null ? ` | Ramalan ${esc(item.next_label)}: <b>${fmtSmart(item.next_forecast)}</b>` : "";
          return `
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.6rem;padding:0.65rem 0;border-bottom:1px solid #F3ECEF;">
              <div>
                <div style="display:flex;align-items:center;flex-wrap:wrap;gap:0.45rem;margin-bottom:0.2rem;">
                  <span class="chip">${esc(item.action_type)}</span>
                  <b style="font-size:0.93rem;">${esc(item.dataset_name)}</b>
                  <span style="color:var(--muted);font-size:0.78rem;">· ${esc(item.created_at)}</span>
                </div>
                <div style="font-size:0.82rem;color:#4B5563;">
                  Model <b>${mLbl}</b> · α ${fmt(item.alpha, 2)} · β ${fmt(item.beta, 2)} · γ ${fmt(item.gamma, 2)} · L ${item.season_length} (${item.n_train}/${item.n_test})
                  | <span class="text-pink">${mape_str(mapeStr)}</span> (${esc(item.lewis)})${fcStr}
                </div>
              </div>
              <div style="display:flex;gap:0.4rem;">
                <button class="btn btn-sm hist-load-btn" data-id="${item.id}">Muat Ulang</button>
                <button class="btn btn-sm hist-del-btn" data-id="${item.id}" title="Hapus">🗑️</button>
              </div>
            </div>
          `;
        }).join("")
      : `<div class="callout">Belum ada riwayat tersimpan. Lakukan <b>Proses Prediksi</b>, <b>Grid Search</b>, atau klik <b>Simpan Kondisi Sekarang</b>.</div>`;

    html += `
      <div class="card">
        <div class="card-title-row">
          <h3 class="card-title">Daftar Track Record (${filtered.length})</h3>
          ${filtered.length ? `
            <div style="display:flex;gap:0.45rem;">
              <button class="btn btn-sm" id="btn-export-hist">⬇ Ekspor CSV</button>
              <button class="btn btn-sm" id="btn-clear-hist">Bersihkan Semua</button>
            </div>
          ` : ""}
        </div>
        ${itemsHtml}
      </div>
    `;
    main.innerHTML = html;

    function mape_str(s) { return s; }

    document.getElementById("hist-search").oninput = (e) => { state.histSearch = e.target.value; render(); };
    document.getElementById("hist-model").onchange = (e) => { state.histModelFilter = e.target.value; render(); };
    document.getElementById("btn-save-now").onclick = () => {
      if (!state.evalData) { setAlert("Data belum valid untuk disimpan.", "error"); return; }
      saveHistory("Simpan Manual");
      render();
      showToast("Kondisi aktif disimpan ke Riwayat.");
    };
    document.querySelectorAll(".hist-load-btn").forEach((b) => {
      b.onclick = () => loadHistoryEntry(Number(b.dataset.id));
    });
    document.querySelectorAll(".hist-del-btn").forEach((b) => {
      b.onclick = () => {
        setHistoryList(getHistoryList().filter((r) => r.id !== Number(b.dataset.id)));
        render();
      };
    });
    const btnClr = document.getElementById("btn-clear-hist");
    if (btnClr) btnClr.onclick = () => { localStorage.removeItem(HISTORY_KEY); render(); };
    const btnExp = document.getElementById("btn-export-hist");
    if (btnExp) {
      btnExp.onclick = () => {
        const cols = ["created_at", "action_type", "dataset_name", "model_type", "alpha", "beta", "gamma", "season_length", "n_train", "n_test", "mse_train", "mape_train", "mse_test", "mape_test", "next_forecast", "lewis"];
        const csv = [cols.join(","), ...filtered.map((r) => cols.map((c) => JSON.stringify(r[c] ?? "")).join(","))].join("\n");
        const blob = new Blob(["\uFEFF" + csv], { type: "text/csv;charset=utf-8;" });
        const link = document.createElement("a");
        link.href = URL.createObjectURL(blob);
        link.download = "Riwayat_Holt_Winters.csv";
        link.click();
      };
    }
  }

  function renderUnduh(main) {
    const val = validateLocal();
    const ev = state.evalData;
    let html = pageHeader("Unduh Hasil", "Pilih file yang ingin diunduh sesuai kebutuhan Anda");
    if (!val.ok || !ev) {
      html += `<div class="alert-box alert-error">${esc(state.errorMsg || "Data belum valid.")}</div>`;
      main.innerHTML = html;
      return;
    }

    const modelLbl = state.modelType === "additive" ? "Aditif" : "Multiplikatif";
    const { alpha, beta, gamma } = getActiveParams();
    const mShow = ev.test_metrics || ev.train_metrics;
    const mTag = ev.test_metrics ? "uji" : "latih";
    const strip = ev.future.slice(0, 12);

    html += `
      <div style="margin-bottom:0.85rem;display:flex;align-items:center;gap:0.75rem;flex-wrap:wrap;">
        <span style="font-size:0.86rem;font-weight:600;color:#374151;">Model yang diunduh:</span>
        <div class="seg-group">
          <button class="seg-btn ${state.modelType === "additive" ? "active" : ""}" id="dl-m-add">Aditif</button>
          ${val.canMultiplicative ? `<button class="seg-btn ${state.modelType === "multiplicative" ? "active" : ""}" id="dl-m-mul">Multiplikatif</button>` : ""}
        </div>
      </div>

      <div class="card">
        <div class="dl-row">
          <div><span class="chip" style="margin-right:0.45rem;">Disarankan</span><b>1. Laporan Lengkap — ${modelLbl} (Hitungan + Ramalan)</b></div>
          <div class="dl-actions">
            <button class="btn btn-primary" id="btn-dl-full-xlsx">⬇ Unduh Excel (${modelLbl})</button>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="dl-row">
          <div><span class="chip-grey" style="margin-right:0.45rem;">Khusus Hitungan</span><b>2. Tabel Perhitungan Langkah — ${modelLbl}</b></div>
          <div class="dl-actions">
            <button class="btn" id="btn-dl-calc-xlsx">⬇ Excel</button>
            <button class="btn" id="btn-dl-calc-csv">CSV</button>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="dl-row">
          <div><span class="chip-grey" style="margin-right:0.45rem;">Khusus Ramalan</span><b>3. Ramalan ${ev.horizon} Bulan ke Depan — ${modelLbl}</b></div>
          <div class="dl-actions">
            <button class="btn" id="btn-dl-fc-xlsx">⬇ Excel</button>
            <button class="btn" id="btn-dl-fc-csv">CSV</button>
          </div>
        </div>
      </div>

      <div class="card">
        <h3 class="card-title" style="margin-bottom:0.45rem;">Ringkasan yang Akan Diunduh</h3>
        <div class="kv-row"><span class="kv-key">Model</span><span class="kv-val">Holt-Winters ${modelLbl}</span></div>
        <div class="kv-row"><span class="kv-key">Parameter</span><span class="kv-val">α ${fmt(alpha, 2)} · β ${fmt(beta, 2)} · γ ${fmt(gamma, 2)} · L ${ev.season_length}</span></div>
        <div class="kv-row"><span class="kv-key">Data</span><span class="kv-val">${ev.n_total} bulan (${fmtMonthShort(state.dates[0])} – ${fmtMonthShort(state.dates[ev.n_total - 1])})</span></div>
        <div class="kv-row"><span class="kv-key">MSE / RMSE / MAE ${mTag}</span><span class="kv-val">${fmt(mShow.mse, 0)} / ${fmt(mShow.rmse, 0)} / ${fmt(mShow.mae, 0)}</span></div>
        <div class="kv-row"><span class="kv-key">MAPE ${mTag}</span><span class="kv-val">${mShow.mape !== null ? fmt(mShow.mape, 2) + "%" : "-"} (${esc(mShow.lewis)})</span></div>

        <div style="font-size:0.9rem;font-weight:700;margin:0.9rem 0 0.45rem;">Ramalan ${strip.length} Bulan ke Depan</div>
        <div class="table-wrap">
          <table class="hw-table">
            <thead><tr>${strip.map((r) => `<th>${esc(r.bulan)}</th>`).join("")}</tr></thead>
            <tbody><tr>${strip.map((r) => `<td>${fmtSmart(r.ramalan)}</td>`).join("")}</tr></tbody>
          </table>
        </div>
      </div>
    `;
    main.innerHTML = html;

    document.getElementById("dl-m-add").onclick = async () => { state.modelType = "additive"; await runEvaluate(); };
    const dlMul = document.getElementById("dl-m-mul");
    if (dlMul) dlMul.onclick = async () => { state.modelType = "multiplicative"; await runEvaluate(); };

    const commonPayload = () => ({
      dates: state.dates, values: state.values, labels: state.labels,
      value_label: state.valueLabel, source_note: state.sourceNote,
      n_train: ev.n_train, season_length: ev.season_length, model_type: state.modelType,
      alpha, beta, gamma, horizon: ev.horizon,
    });

    document.getElementById("btn-dl-full-xlsx").onclick = () =>
      downloadBinary("/api/export-excel", { ...commonPayload(), kind: "full" }, `Holt_Winters_${modelLbl}_Lengkap.xlsx`);
    document.getElementById("btn-dl-calc-xlsx").onclick = () =>
      downloadBinary("/api/export-excel", { ...commonPayload(), kind: "calc" }, `Perhitungan_HW_${modelLbl}.xlsx`);
    document.getElementById("btn-dl-fc-xlsx").onclick = () =>
      downloadBinary("/api/export-excel", { ...commonPayload(), kind: "forecast" }, `Ramalan_HW_${modelLbl}_${ev.horizon}bulan.xlsx`);
    document.getElementById("btn-dl-calc-csv").onclick = () =>
      downloadBinary("/api/export-csv", { ...commonPayload(), kind: "calc" }, `Perhitungan_HW_${modelLbl}.csv`);
    document.getElementById("btn-dl-fc-csv").onclick = () =>
      downloadBinary("/api/export-csv", { ...commonPayload(), kind: "forecast" }, `Ramalan_HW_${modelLbl}_${ev.horizon}bulan.csv`);
  }

  function updateNavPills() {
    document.querySelectorAll(".nav-pill").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.page === state.page);
    });
  }

  function render() {
    updateNavPills();
    const main = document.getElementById("main-content");
    if (state.page === "Dashboard") renderDashboard(main);
    else if (state.page === "Data") renderData(main);
    else if (state.page === "Prediksi") renderPrediksi(main);
    else if (state.page === "Perhitungan") renderPerhitungan(main);
    else if (state.page === "Evaluasi") renderEvaluasi(main);
    else if (state.page === "Riwayat") renderRiwayat(main);
    else if (state.page === "Unduh") renderUnduh(main);
  }

  document.addEventListener("DOMContentLoaded", async () => {
    document.querySelectorAll(".nav-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.page = btn.dataset.page;
        setAlert("");
        render();
      });
    });

    try {
      const s = await apiJson("/api/sample");
      state.dates = s.dates;
      state.values = s.values;
      state.labels = s.labels;
      state.valueLabel = s.value_label;
      state.unitLabel = s.unit_label;
      state.datasetName = s.dataset_name;
      await runEvaluate();
    } catch (e) {
      setAlert(`Gagal memuat data awal: ${e.message}`, "error");
    }
  });
})();

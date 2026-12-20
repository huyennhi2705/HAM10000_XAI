(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const fmtPct = (p) => (p * 100).toFixed(p < 0.1 ? 1 : 0) + "%";
  const LEVELS = { cao: "Cao", trung_binh: "Trung bình", thap: "Thấp" };
  const REASONS = { anh_qua_mo: "ảnh bị mờ", anh_qua_toi: "ảnh quá tối", anh_qua_sang: "ảnh quá sáng" };
  const SEX = { male: "Nam", female: "Nữ", unknown: "Không rõ" };

  let file = null, objectUrl = null, busy = false, lastTarget = null;

  /* ---------- tab ---------- */
  const tabs = ["analyze", "history", "model"];
  function showTab(name) {
    tabs.forEach((t) => {
      $("tab-" + t).hidden = t !== name;
      $("t-" + t).setAttribute("aria-selected", String(t === name));
    });
    if (name === "history") loadHistory(true);
    if (name === "model") loadModel();
  }
  tabs.forEach((t) => $("t-" + t).addEventListener("click", () => showTab(t)));

  /* ---------- chọn ảnh ---------- */
  const stage = $("stage"), input = $("file");
  stage.addEventListener("click", (e) => { if (!stage.classList.contains("has-result") && !busy) input.click(); });
  stage.addEventListener("keydown", (e) => { if ((e.key === "Enter" || e.key === " ") && !busy) { e.preventDefault(); input.click(); } });
  input.addEventListener("change", () => input.files[0] && setFile(input.files[0]));
  ["dragenter", "dragover"].forEach((ev) => stage.addEventListener(ev, (e) => { e.preventDefault(); stage.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((ev) => stage.addEventListener(ev, (e) => { e.preventDefault(); stage.classList.remove("drag"); }));
  stage.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) setFile(f); });
  document.addEventListener("paste", (e) => {
    const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
    if (item) setFile(item.getAsFile());
  });

  function resetResult() {
    $("verdict-body").hidden = true; $("verdict-error").hidden = true; $("verdict-empty").hidden = false;
    $("reliability").hidden = true; $("details").hidden = true;
    $("img-heat").hidden = true; $("divider").hidden = true; $("slider-row").hidden = true; $("legend").hidden = true;
    stage.classList.remove("has-result"); lastTarget = null;
  }

  function setFile(f) {
    if (!f.type.startsWith("image/")) return showError("File không phải ảnh", "Hãy chọn file JPG hoặc PNG.");
    file = f;
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(f);
    resetResult();
    $("img-base").src = objectUrl; $("img-base").hidden = false; $("empty").hidden = true;
    $("go").disabled = false;
    $("go").focus();
  }

  /* ---------- gửi phân tích ---------- */
  $("form").addEventListener("submit", (e) => { e.preventDefault(); analyze({}); });

  async function analyze({ forceOverride = false, explainClass = null }) {
    if (!file || busy) return;
    busy = true; $("go").disabled = true; $("busy").hidden = false;
    $("busy-text").textContent = explainClass ? "Đang tạo giải thích cho nhóm đã chọn…" : "Đang phân tích…";
    const fd = new FormData();
    fd.append("file", file);
    if ($("age").value !== "") fd.append("age", $("age").value);
    const sex = document.querySelector('input[name="sex"]:checked').value;
    if (sex) fd.append("sex", sex);
    fd.append("force", forceOverride || $("force").checked ? "true" : "false");
    fd.append("explain", $("explain").checked ? "true" : "false");
    if (explainClass) fd.append("explain_class", explainClass);
    try {
      const res = await fetch("/api/analyze", { method: "POST", body: fd });
      const data = await res.json().catch(() => ({}));
      if (res.status === 422 && data.error === "quality") return showQualityReject(data);
      if (!res.ok) return showError("Không phân tích được", errText(data, res.status));
      render(data);
    } catch (err) {
      showError("Không kết nối được máy chủ", "Kiểm tra rằng backend đang chạy (python run.py) rồi thử lại.");
    } finally {
      busy = false; $("go").disabled = !file; $("busy").hidden = true;
    }
  }
  function errText(d, status) {
    const x = d.detail ?? d.message;
    if (typeof x === "string") return x;
    if (Array.isArray(x)) return x.map((i) => i.msg).join("; ");
    return "Lỗi " + status + ".";
  }

  function showError(title, text, actions = []) {
    $("verdict-empty").hidden = true; $("verdict-body").hidden = true;
    const box = $("verdict-error"); box.hidden = false; box.replaceChildren();
    const h = document.createElement("h2"); h.textContent = title;
    const p = document.createElement("p"); p.textContent = text;
    box.append(h, p);
    if (actions.length) {
      const row = document.createElement("div"); row.className = "actions";
      actions.forEach(({ label, onClick, primary }) => {
        const b = document.createElement("button"); b.type = "button"; b.textContent = label;
        b.className = primary ? "primary" : "secondary"; b.addEventListener("click", onClick); row.append(b);
      });
      box.append(row);
    }
  }

  function showQualityReject(d) {
    const why = d.quality.reasons.map((r) => REASONS[r] || r).join(", ");
    showError("Ảnh chưa đạt chất lượng", `Phát hiện: ${why}. Hãy chụp lại ảnh rõ nét, đủ sáng, hoặc vẫn phân tích nhưng kết quả có thể kém tin cậy.`, [
      { label: "Vẫn phân tích", primary: true, onClick: () => analyze({ forceOverride: true }) },
      { label: "Chọn ảnh khác", onClick: () => input.click() },
    ]);
    renderQuality(d.quality); $("details").hidden = false; $("timing").parentElement.hidden = true;
  }

  /* ---------- hiển thị kết quả ---------- */
  function render(d) {
    $("verdict-empty").hidden = true; $("verdict-error").hidden = true; $("verdict-body").hidden = false;
    $("v-label").textContent = d.prediction.label;
    $("v-prob").innerHTML = `Xác suất mô hình gán: <b>${fmtPct(d.prediction.confidence)}</b>`;
    const flag = $("v-flag");
    flag.hidden = !d.prediction.needs_specialist;
    flag.textContent = "Nhóm này là ác tính hoặc tiền ác tính. Cần bác sĩ chuyên khoa da liễu xem xét.";

    const target = d.explanation?.target.code ?? null;
    lastTarget = target;
    const ul = $("probs"); ul.replaceChildren();
    d.probabilities.forEach((p, i) => {
      const li = document.createElement("li");
      const b = document.createElement("button"); b.type = "button";
      b.className = (i === 0 ? "top " : "") + (p.needs_specialist ? "risk" : "");
      b.setAttribute("aria-pressed", String(p.code === target));
      b.title = "Xem giải thích cho nhóm này";
      b.disabled = !$("explain").checked;
      const nm = document.createElement("span"); nm.className = "nm"; nm.textContent = p.label;
      const pc = document.createElement("span"); pc.className = "pc"; pc.textContent = fmtPct(p.p);
      const bar = document.createElement("span"); bar.className = "bar";
      const fill = document.createElement("i"); fill.style.width = Math.max(p.p * 100, 0.6) + "%"; bar.append(fill);
      b.append(nm, pc, bar);
      b.addEventListener("click", () => analyze({ explainClass: p.code }));
      li.append(b); ul.append(li);
    });

    if (d.explanation) {
      $("img-base").src = d.explanation.image; $("img-heat").src = d.explanation.overlay;
      $("img-heat").hidden = false; $("divider").hidden = false; $("slider-row").hidden = false; $("legend").hidden = false;
      stage.classList.add("has-result"); setPos(55);
      $("slider").value = 55;
      renderReliability(d.explanation);
    } else {
      $("reliability").hidden = true; $("img-heat").hidden = true; $("divider").hidden = true;
      $("slider-row").hidden = true; $("legend").hidden = true; stage.classList.remove("has-result");
    }
    renderQuality(d.quality); renderTiming(d.timing_ms);
    $("details").hidden = false; $("timing").parentElement.hidden = false;
    $("disclaimer").textContent = d.disclaimer;
  }

  function setPos(v) { stage.style.setProperty("--pos", v + "%"); }
  $("slider").addEventListener("input", (e) => setPos(e.target.value));
  let dragging = false;
  const posFrom = (ev) => { const r = stage.getBoundingClientRect(); return Math.min(100, Math.max(0, ((ev.clientX - r.left) / r.width) * 100)); };
  stage.addEventListener("pointerdown", (ev) => { if (stage.classList.contains("has-result")) { dragging = true; stage.setPointerCapture(ev.pointerId); const v = posFrom(ev); setPos(v); $("slider").value = v; } });
  stage.addEventListener("pointermove", (ev) => { if (dragging) { const v = posFrom(ev); setPos(v); $("slider").value = v; } });
  stage.addEventListener("pointerup", () => { dragging = false; });

  function renderQuality(q) {
    const t = q.thresholds, dl = $("quality"); dl.replaceChildren();
    const row = (k, v, bad) => { const a = document.createElement("dt"), b = document.createElement("dd"); a.textContent = k; b.textContent = v; if (bad) b.className = "bad"; dl.append(a, b); };
    row("Kết luận", q.ok ? "Đạt" : "Chưa đạt: " + q.reasons.map((r) => REASONS[r] || r).join(", "), !q.ok);
    row("Độ nét (cần ≥ " + t.blur_min.toFixed(1) + ")", q.blur_var.toFixed(1), q.reasons.includes("anh_qua_mo"));
    row("Độ sáng (cần " + t.brightness_min.toFixed(0) + " đến " + t.brightness_max.toFixed(0) + ")", q.brightness.toFixed(1),
      q.reasons.includes("anh_qua_toi") || q.reasons.includes("anh_qua_sang"));
  }
  function renderTiming(t) {
    const dl = $("timing"); dl.replaceChildren();
    const names = [["decode_ms", "Đọc và đổi cỡ ảnh"], ["quality_ms", "Kiểm tra chất lượng"], ["preprocess_ms", "Tiền xử lý"],
      ["inference_ms", "Suy luận"], ["gradcam_ms", "Grad-CAM"], ["reliability_ms", "Độ tin cậy giải thích"],
      ["render_ms", "Vẽ ảnh chồng"], ["db_ms", "Ghi lịch sử"], ["total_ms", "Tổng"]];
    names.forEach(([k, label]) => {
      if (t[k] == null) return;
      const a = document.createElement("dt"), b = document.createElement("dd");
      a.textContent = label; b.textContent = t[k].toFixed(1) + " ms"; if (k === "total_ms") b.style.fontWeight = "700";
      dl.append(a, b);
    });
  }

  function renderReliability(ex) {
    const r = ex.reliability;
    $("reliability").hidden = false;
    const lv = $("rel-level"); lv.className = "rel-level " + r.level; lv.textContent = LEVELS[r.level];
    const pct = Math.round(Math.abs(r.score) * 100);
    const name = ex.target.label;
    let s;
    if (r.score > 0.005) s = `Khi xóa dần vùng Grad-CAM nhấn mạnh, xác suất nhóm "${name}" giảm nhanh hơn xóa ngẫu nhiên khoảng ${pct}% (diện tích dưới đường ${r.auc_cam.toFixed(3)} so với ${r.auc_random.toFixed(3)}).`;
    else s = `Xóa vùng Grad-CAM nhấn mạnh không làm xác suất nhóm "${name}" giảm nhanh hơn xóa ngẫu nhiên (${r.auc_cam.toFixed(3)} so với ${r.auc_random.toFixed(3)}). Không nên dựa vào vùng được tô sáng của ảnh này.`;
    if (!ex.target_is_prediction) s += " Bản đồ này giải thích cho nhóm bạn chọn, không phải nhóm mô hình dự đoán.";
    $("rel-sentence").textContent = s;
    chart(r);
  }

  function chart(r) {
    const W = 520, H = 270, L = 48, R = 14, T = 16, B = 44, iw = W - L - R, ih = H - T - B;
    const x = (f) => L + f * iw, y = (p) => T + (1 - p) * ih;
    const top = Math.max(0.05, Math.ceil(Math.max(...r.p_cam, ...r.p_random) * 20) / 20);
    const yy = (p) => T + (1 - p / top) * ih;
    const path = (arr) => arr.map((p, i) => (i ? "L" : "M") + x(r.fractions[i]).toFixed(1) + " " + yy(p).toFixed(1)).join(" ");
    const area = path(r.p_random) + " " + r.p_cam.slice().reverse().map((p, i) => "L" + x(r.fractions[r.fractions.length - 1 - i]).toFixed(1) + " " + yy(p).toFixed(1)).join(" ") + " Z";
    let g = "";
    for (let i = 0; i <= 4; i++) {
      const v = (top * i) / 4;
      g += `<line class="grid" x1="${L}" x2="${W - R}" y1="${yy(v)}" y2="${yy(v)}"/><text x="${L - 8}" y="${yy(v) + 4}" text-anchor="end">${Math.round(v * 100)}%</text>`;
      const f = i / 4;
      g += `<text x="${x(f)}" y="${H - B + 18}" text-anchor="middle">${Math.round(f * 100)}%</text>`;
    }
    $("chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Đường xóa dần: xác suất theo tỉ lệ ảnh bị xóa, Grad-CAM so với ngẫu nhiên">
      ${g}<line class="axis" x1="${L}" x2="${W - R}" y1="${yy(0)}" y2="${yy(0)}"/>
      <path class="gap" d="${area}"/>
      <path class="l-rnd" d="${path(r.p_random)}"/><path class="l-cam" d="${path(r.p_cam)}"/>
      <text class="lbl-cam" x="${x(0.34)}" y="${yy(r.p_cam[Math.round(0.34 * (r.p_cam.length - 1))]) + 24}">Xóa theo Grad-CAM</text>
      <text x="${x(0.5)}" y="${yy(r.p_random[Math.round(0.5 * (r.p_random.length - 1))]) - 10}">Xóa ngẫu nhiên</text>
      <text x="${L + iw / 2}" y="${H - 6}" text-anchor="middle">Tỉ lệ điểm ảnh đã bị xóa</text>
      <text transform="translate(12 ${T + ih / 2}) rotate(-90)" text-anchor="middle">Xác suất của nhóm</text></svg>`;
  }

  /* ---------- lịch sử ---------- */
  let hOffset = 0;
  async function loadHistory(reset) {
    if (reset) { hOffset = 0; $("history-body").replaceChildren(); }
    const res = await fetch(`/api/history?limit=20&offset=${hOffset}`);
    const d = await res.json();
    $("history-sub").textContent = d.total ? `${d.total} lần phân tích. Ảnh không được lưu, chỉ lưu kết quả.` : "";
    $("history-empty").hidden = d.total > 0;
    const tb = $("history-body");
    d.items.forEach((it) => {
      const tr = document.createElement("tr");
      const td = (t, cls) => { const c = document.createElement("td"); if (cls) c.className = cls; if (t instanceof Node) c.append(t); else c.textContent = t; tr.append(c); return c; };
      td(new Date(it.created_at).toLocaleString("vi-VN"));
      td(it.prediction ? it.prediction.label : "Bị từ chối do chất lượng ảnh");
      td(it.confidence != null ? fmtPct(it.confidence) : "–");
      const q = document.createElement("span"); q.className = "tag " + (it.quality.ok ? "ok" : "bad");
      q.textContent = it.quality.ok ? "Đạt" : it.quality.reasons.map((r) => REASONS[r] || r).join(", "); td(q);
      if (it.explain_level) { const g = document.createElement("span"); g.className = "tag " + it.explain_level; g.textContent = LEVELS[it.explain_level]; td(g); } else td("–");
      td(it.total_ms.toFixed(0) + " ms", "r");
      const del = document.createElement("button"); del.className = "linkbtn"; del.textContent = "Xóa";
      del.addEventListener("click", async () => { if (confirm("Xóa bản ghi này?")) { await fetch("/api/history/" + it.id, { method: "DELETE" }); loadHistory(true); } });
      td(del);
      tb.append(tr);
    });
    hOffset += d.items.length;
    $("more").hidden = hOffset >= d.total;
  }
  $("more").addEventListener("click", () => loadHistory(false));

  /* ---------- về mô hình ---------- */
  async function loadModel() {
    const grid = $("model-grid"); grid.replaceChildren();
    const [mres, sres] = await Promise.all([fetch("/api/model"), fetch("/api/stats")]);
    if (!mres.ok) { $("model-sub").textContent = (await mres.json()).detail || "Chưa có mô hình."; return; }
    const m = await mres.json(), st = await sres.json();
    $("model-sub").textContent = m.model_version;
    const sec = (title, rows, note) => {
      const s = document.createElement("section"); const h = document.createElement("h3"); h.textContent = title; s.append(h);
      const dl = document.createElement("dl"); dl.className = "kv";
      rows.forEach(([k, v]) => { const a = document.createElement("dt"), b = document.createElement("dd"); a.textContent = k; b.textContent = v; dl.append(a, b); });
      s.append(dl);
      if (note) { const p = document.createElement("p"); p.textContent = note; s.append(p); }
      grid.append(s);
    };
    const cv = m.cv_performance;
    sec("Mô hình", [["Backbone", m.backbone], ["Đầu vào", m.experiment.replaceAll("_", " + ")], ["Thiết bị chạy", m.device],
      ["Phiên bản dữ liệu", m.dataset_version || "–"], ["Chế độ huấn luyện", m.run_mode || "–"]], m.selection_reason);
    if (cv) sec("Hiệu năng (kiểm chứng chéo 5 phần)", [
      ["Độ chính xác cân bằng (BACC)", cv.bacc.toFixed(3)],
      ["Khoảng tin cậy 95%", `${cv.bacc_ci95[0].toFixed(3)} đến ${cv.bacc_ci95[1].toFixed(3)}`],
      ["F1 macro", cv.macro_f1.toFixed(3)]], cv.scheme + ". Đây là số liệu của cả quá trình huấn luyện, không phải độ chính xác trên ảnh bạn vừa tải.");
    const g = m.global_xai;
    if (g) sec("Độ tin cậy Grad-CAM (xóa dần, trên mẫu kiểm tra)", [
      ["Số ảnh đánh giá", g.n_images], ["Diện tích dưới đường, Grad-CAM", g.auc_gradcam_mean.toFixed(3)],
      ["Diện tích dưới đường, ngẫu nhiên", g.auc_random_mean.toFixed(3)]], "Diện tích thấp hơn nghĩa là bản đồ chỉ đúng vùng quan trọng hơn.");
    sec("Thời gian phản hồi", [["Số lần phân tích", st.n_latency],
      ["Tổng, trung vị", st.latency_total_ms ? st.latency_total_ms.p50 + " ms" : "–"],
      ["Tổng, p95", st.latency_total_ms ? st.latency_total_ms.p95 + " ms" : "–"],
      ["Chỉ suy luận, p95", st.latency_inference_ms ? st.latency_inference_ms.p95 + " ms" : "–"],
      ["Ảnh bị từ chối chất lượng", st.rejected_quality]], "Tổng gồm cả Grad-CAM và tính độ tin cậy giải thích.");
    const cls = document.createElement("section"); const h = document.createElement("h3"); h.textContent = "7 nhóm chẩn đoán"; cls.append(h);
    const ul = document.createElement("ul"); m.classes.forEach((c) => { const li = document.createElement("li"); li.textContent = `${c.code}: ${c.label}`; ul.append(li); });
    cls.append(ul); grid.append(cls);
    sec("Ngưỡng chất lượng ảnh", [["Độ nét tối thiểu", m.quality_thresholds.blur_min.toFixed(1)],
      ["Độ sáng tối thiểu", m.quality_thresholds.brightness_min.toFixed(1)], ["Độ sáng tối đa", m.quality_thresholds.brightness_max.toFixed(1)]],
      "Suy ra từ phân phối ảnh huấn luyện (phân vị 2% độ nét, 1% và 99% độ sáng).");
    $("rel-thresholds").textContent = `Mức phân loại (tạm thời): Cao khi chỉ số ≥ ${m.explain_levels.high}, Trung bình khi ≥ ${m.explain_levels.mid}, còn lại là Thấp. Chỉ số = phần diện tích giảm so với xóa ngẫu nhiên.`;
  }

  /* ---------- khởi động ---------- */
  (async function init() {
    try {
      const h = await (await fetch("/api/health")).json();
      const b = $("banner");
      if (h.status !== "ok") { b.hidden = false; b.className = "banner err"; b.textContent = h.detail || "Chưa có mô hình. Chạy scripts/export_model.py rồi khởi động lại."; return; }
      const m = await (await fetch("/api/model")).json();
      if (m.run_mode && m.run_mode !== "main" && m.run_mode !== "full") { b.hidden = false; b.textContent = `Đang dùng mô hình chế độ "${m.run_mode}": chỉ để kiểm tra hệ thống, chưa phải kết quả khoa học.`; }
      $("rel-thresholds").textContent = `Mức phân loại (tạm thời): Cao khi chỉ số ≥ ${m.explain_levels.high}, Trung bình khi ≥ ${m.explain_levels.mid}, còn lại là Thấp. Chỉ số = phần diện tích giảm so với xóa ngẫu nhiên.`;
      $("disclaimer").textContent = m.disclaimer;
    } catch (e) { /* backend chưa chạy */ }
  })();
})();

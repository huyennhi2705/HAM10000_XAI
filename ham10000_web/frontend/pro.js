(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };
  const CODES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"];
  const EN = { akiec: "Actinic keratoses and intraepithelial carcinoma", bcc: "Basal cell carcinoma", bkl: "Benign keratosis-like lesions", df: "Dermatofibroma", mel: "Melanoma", nv: "Melanocytic nevi", vasc: "Vascular lesions" };
  const NAMES = {}, cards = {};
  const pct = (p) => p == null ? "–" : (p * 100).toFixed(1) + "%";
  const caseId = (r) => "CA-" + String(r.id).padStart(6, "0");
  const date = (s) => new Date(/(Z|[+-]\d\d:\d\d)$/.test(s) ? s : s + "Z"); // máy chủ lưu giờ UTC
  const when = (r) => date(r.created_at).toLocaleString("vi-VN");
  const label = (r) => r.prediction ? r.prediction.label : "Bị từ chối do chất lượng ảnh";

  async function records() {
    const all = [];
    for (;;) {
      const res = await fetch(`/api/history?limit=200&offset=${all.length}`);
      if (!res.ok) throw new Error();
      const d = await res.json();
      all.push(...d.items);
      if (!d.items.length || all.length >= d.total) return all;
    }
  }
  function table(box, rows, onChange) {
    const head = el("tr", {}, ...["Mã ca", "Thời gian", "Nhóm dự đoán", "Xác suất", "Thao tác"].map((t) => el("th", { textContent: t })));
    const body = rows.map((r) => {
      const ops = el("td", {}, el("button", { className: "linkbtn", textContent: "Xem chi tiết", onclick: () => detail(r) }));
      if (onChange) ops.append(" ", el("button", { className: "linkbtn", textContent: "Xóa", onclick: async () => {
        if (!confirm(`Xóa ${caseId(r)}?`)) return;
        const res = await fetch("/api/history/" + r.id, { method: "DELETE" });
        toast(res.ok ? "Đã xóa " + caseId(r) : "Không xóa được bản ghi"); onChange();
      } }));
      return el("tr", {}, ...[caseId(r), when(r), label(r), pct(r.confidence)].map((t) => el("td", { textContent: t })), ops);
    });
    box.replaceChildren(rows.length ? el("table", { className: "history" }, el("thead", {}, head), el("tbody", {}, ...body)) : el("p", { textContent: "Không có ca phân tích phù hợp." }));
  }
  function detail(r) {
    const probs = Object.entries(r.probabilities || {}).sort((a, b) => b[1] - a[1]);
    const info = [["Thời gian", when(r)], ["Kết quả của mô hình", label(r)], ["Xác suất", pct(r.confidence)], ["Tuổi", r.age ?? "Không rõ"],
      ["Giới tính", { male: "Nam", female: "Nữ" }[r.sex] || "Không rõ"], ["Tên file", r.filename || "–"],
      ["Chất lượng ảnh", r.quality.ok ? "Đạt" : "Chưa đạt"], ["Độ tin cậy giải thích", { cao: "Cao", trung_binh: "Trung bình", thap: "Thấp" }[r.explain_level] || "–"], ["Phiên bản mô hình", r.model_version || "–"]];
    const d = $("case");
    d.replaceChildren(el("h2", { textContent: caseId(r) }), thumb(r),
      el("dl", { className: "kv" }, ...info.flatMap(([k, v]) => [el("dt", { textContent: k }), el("dd", { textContent: v })])),
      bars(probs.map(([c, p]) => [NAMES[c] || c, p, pct(p)])),
      el("p", { className: "kind", textContent: "Bản đồ Grad-CAM không được lưu. Kết quả chỉ để tham khảo, bác sĩ cần đánh giá." }),
      el("button", { className: "secondary", textContent: "Đóng", onclick: () => d.close() }));
    d.showModal();
  }
  function bars(rows) {
    const max = Math.max(...rows.map((r) => r[1]), 0) || 1;
    return el("ul", { className: "dist" }, ...rows.map(([name, v, text]) => {
      const i = el("i"); i.style.width = (v / max) * 100 + "%";
      return el("li", {}, el("span", { textContent: name }), el("b", { textContent: text }), i);
    }));
  }
  function toast(text) { const t = $("toast"); t.textContent = text; t.hidden = false; clearTimeout(toast.t); toast.t = setTimeout(() => (t.hidden = true), 3500); }

  async function dashboard() {
    try {
      const all = await records(), ok = all.filter((r) => r.prediction);
      const today = new Date().toDateString();
      const stats = [["Tổng số lượt phân tích", all.length], ["Lượt phân tích hôm nay", all.filter((r) => date(r.created_at).toDateString() === today).length],
        ["Ca dự đoán nhóm cần chuyên khoa xem", ok.filter((r) => r.prediction.needs_specialist).length], ["Ảnh bị từ chối do chất lượng", all.length - ok.length]];
      $("kpis").replaceChildren(...stats.map(([k, v]) => el("div", { className: "card" }, el("p", { textContent: k }), el("strong", { textContent: v }))));
      $("by-class").replaceChildren(bars(CODES.map((c) => { const n = ok.filter((r) => r.prediction.code === c).length; return [NAMES[c], n, n]; })));
      const days = [...Array(14)].map((_, i) => { const d = new Date(); d.setDate(d.getDate() - 13 + i); return d; });
      $("by-day").replaceChildren(bars(days.map((d) => { const n = all.filter((r) => date(r.created_at).toDateString() === d.toDateString()).length; return [d.toLocaleDateString("vi-VN"), n, n]; })));
      table($("recent"), all.slice(0, 5));
    } catch { toast("Không tải được dữ liệu từ máy chủ"); }
  }

  let all = [], page = 0;
  function filtered() {
    const q = $("h-q").value.trim().toLowerCase(), c = $("h-class").value, from = $("h-from").value, to = $("h-to").value;
    const rows = all.filter((r) => {
      const d = date(r.created_at).toLocaleDateString("sv-SE");
      return (!q || `${caseId(r)} ${label(r)} ${r.filename || ""}`.toLowerCase().includes(q)) && (!c || r.prediction?.code === c) && (!from || d >= from) && (!to || d <= to);
    });
    const pages = Math.max(1, Math.ceil(rows.length / 12)); page = Math.min(page, pages - 1);
    gallery($("h-table"), rows.slice(page * 12, page * 12 + 12));
    $("h-page").textContent = `${rows.length} bản ghi, trang ${page + 1}/${pages}`;
    $("h-prev").disabled = page === 0; $("h-next").disabled = page >= pages - 1;
  }
  const thumb = (r) => { const i = el("img", { src: `/api/history/${r.id}/image`, alt: "", loading: "lazy", onerror: () => i.replaceWith(el("div", { className: "noimg", textContent: "Không có ảnh" })) }); return i; };
  function gallery(box, rows) {
    box.replaceChildren(...rows.map((r) => el("article", { className: "card" }, thumb(r),
      el("p", { className: "kind", textContent: `${caseId(r)}, ${when(r)}` }), el("h3", { textContent: label(r) }), el("p", { textContent: pct(r.confidence) }),
      el("button", { className: "linkbtn", textContent: "Xem chi tiết", onclick: () => detail(r) }),
      el("button", { className: "linkbtn", textContent: "Xóa", onclick: async () => {
        if (!confirm(`Xóa ${caseId(r)}?`)) return;
        const res = await fetch("/api/history/" + r.id, { method: "DELETE" });
        toast(res.ok ? "Đã xóa " + caseId(r) : "Không xóa được bản ghi"); loadHistory();
      } }))));
    if (!rows.length) box.textContent = "Không có ca phân tích phù hợp.";
  }
  async function loadHistory() { try { all = await records(); filtered(); } catch { toast("Không tải được lịch sử"); } }

  function library() {
    const q = $("l-q").value.trim().toLowerCase(), g = $("l-group").value, only = location.hash.split("-")[1];
    CODES.forEach((c) => {
      const a = cards[c];
      a.hidden = only ? c !== only : !(a.textContent.toLowerCase().includes(q) && (!g || (g === "risk") === a.classList.contains("risk")));
      a.querySelector(".more").hidden = !only;
      a.querySelector("a").textContent = only ? "Quay lại danh sách" : "Xem chi tiết";
      a.querySelector("a").href = only ? "#library" : "#library-" + c;
    });
    $("l-tools").hidden = !!only;
  }

  const COUNT = { akiec: 327, bcc: 514, bkl: 1099, df: 115, mel: 1113, nv: 6705, vasc: 142 };
  document.querySelectorAll(".library article").forEach((a) => {
    const c = a.querySelector(".kind").textContent.split("mã ")[1];
    cards[c] = a; NAMES[c] = a.querySelector("h3").textContent;
    const img = el("img", { src: `img/${c}.jpg`, alt: "Ảnh minh họa " + NAMES[c], onerror: () => img.remove() });
    a.append(img, el("p", { className: "more", textContent: `Tên tiếng Anh: ${EN[c]}. Số ảnh trong HAM10000: ${COUNT[c]}.` }), el("a", { className: "btn" }));
  });
  CODES.forEach((c) => $("h-class").add(new Option(NAMES[c], c)));
  ["l-q", "l-group"].forEach((i) => $(i).addEventListener("input", library));
  ["h-q", "h-class", "h-from", "h-to"].forEach((i) => $(i).addEventListener("input", () => { page = 0; filtered(); }));
  $("h-prev").onclick = () => { page--; filtered(); };
  $("h-next").onclick = () => { page++; filtered(); };
  document.querySelectorAll("[data-pos]").forEach((b) => b.onclick = () => { $("stage").style.setProperty("--pos", b.dataset.pos + "%"); $("slider").value = b.dataset.pos; });
  document.addEventListener("tab", (e) => {
    const name = e.detail, title = $("t-" + name).textContent;
    $("page-title").textContent = title;
    $("crumb").textContent = name === "home" ? title : "Trang chủ / " + title;
    if (name === "home") dashboard();
    if (name === "history") loadHistory();
    if (name === "library") library();
  });
})();

// Renders the numbers from data/*.js (generated from results/). Nothing here is typed by hand.
(function () {
  "use strict";
  var MINUS = "−";
  var LABELS = {
    "Generation only": "Generation only (reference)",
    "Dense, w=1": "Dense, w = 1 (reference)",
    "joint_w01": "Dense, w = 0.1",
    "joint_w003": "Dense, w = 0.03",
    "joint_w001": "Dense, w = 0.01",
    "task": "Task routing, w = 1",
    "task_w01": "Task routing, w = 0.1",
    "task_w003": "Task routing, w = 0.03",
    "per_loss": "Per-loss clipping",
    "per_task_norm": "Per-task normalised gradients",
    "per_task_adam": "Per-task Adam",
    "modal": "Modality routing",
    "depth_1_003": "Depth allocation 1 / 0.03",
    "depth_03_003": "Depth allocation 0.3 / 0.03",
    "depth_003_1": "Depth allocation 0.03 / 1",
    "ssadam": "StepShare-Adam"
  };

  function sign(x, digits) {
    if (x === null || x === undefined) return "—";
    var s = Math.abs(x).toFixed(digits);
    if (Number(s) === 0) return "0";
    return (x < 0 ? MINUS : "+") + s;
  }

  function fillFacts() {
    if (!window.FACTS) return;
    document.querySelectorAll("[data-v]").forEach(function (el) {
      var v = window.FACTS[el.getAttribute("data-v")];
      if (typeof v !== "number") return;
      var key = el.getAttribute("data-v");
      var text = /Recovery|CI/.test(key) ? String(Math.round(v)) : Math.abs(v).toFixed(1);
      if (v < 0) text = MINUS + text;
      el.textContent = text;
    });
    var c = document.getElementById("commit");
    if (c) c.textContent = window.FACTS.commit;
  }

  function renderTable() {
    var body = document.querySelector("#t2 tbody");
    if (!body || !window.TABLE2) return;
    window.TABLE2.rows.forEach(function (r) {
      var tr = document.createElement("tr");
      if (r.name === "ssadam") tr.className = "hl";
      var cells = [
        LABELS[r.name] || r.name,
        String(r.n),
        recoveryCell(r),
        sign(r.dNLL, 2),
        sign(r.L28, 1),
        sign(r.worst_coco, 1),
        sign(r.worst_in100, 1)
      ];
      cells.forEach(function (text, i) {
        var td = document.createElement(i === 0 ? "th" : "td");
        if (i === 0) td.scope = "row";
        if (i === 2) {
          td.className = "rec";
        }
        td.textContent = text;
        tr.appendChild(td);
      });
      body.appendChild(tr);
    });
  }

  function recoveryCell(r) {
    if (r.recovery_scale1 === null || r.name === "Dense, w=1" || r.name === "Generation only") return "—";
    var ci = r.recovery_scale1_ci95 === null ? "" : " ± " + Math.round(r.recovery_scale1_ci95);
    return Math.round(r.recovery_scale1) + ci;
  }

  function renderShare() {
    var host = document.getElementById("share-chart");
    if (!host || !window.SHARE) return;
    var arms = [["dense_w1", "Dense, w = 1"], ["dense_w003", "Dense, w = 0.03"],
                ["per_task_adam", "Per-task Adam"], ["stepshare_adam", "StepShare-Adam"]];
    var parts = ["all", "shallow", "deep"];
    var colors = ["#2a78d6", "#1baf7a", "#eb6834"];
    var W = 640, H = 260, L = 150, B = 34, plotW = W - L - 60, plotH = H - B - 10;
    var max = 46;
    var ns = "http://www.w3.org/2000/svg";
    var svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);
    svg.setAttribute("width", "100%");
    svg.setAttribute("role", "presentation");
    arms.forEach(function (arm, i) {
      var vals = window.SHARE.arms[arm[0]].mean_all_shallow_deep;
      var y0 = 10 + i * (plotH / arms.length);
      var band = plotH / arms.length;
      var label = document.createElementNS(ns, "text");
      label.setAttribute("x", 0); label.setAttribute("y", y0 + band / 2 + 4);
      label.setAttribute("class", "axis");
      label.textContent = arm[1];
      svg.appendChild(label);
      parts.forEach(function (p, j) {
        var bh = (band - 14) / 3;
        var y = y0 + j * bh;
        var w = Math.max(1, plotW * vals[j] / max);
        var rect = document.createElementNS(ns, "rect");
        rect.setAttribute("x", L); rect.setAttribute("y", y);
        rect.setAttribute("width", w); rect.setAttribute("height", bh - 2);
        rect.setAttribute("fill", colors[j]);
        rect.setAttribute("rx", 2);
        var title = document.createElementNS(ns, "title");
        title.textContent = arm[1] + ", " + p + ": " + vals[j].toFixed(1) + "%";
        rect.appendChild(title);
        svg.appendChild(rect);
        var val = document.createElementNS(ns, "text");
        val.setAttribute("x", L + w + 6); val.setAttribute("y", y + bh / 2 + 3);
        val.setAttribute("class", "val");
        val.textContent = vals[j].toFixed(1) + "%";
        svg.appendChild(val);
      });
    });
    var legend = document.createElement("div");
    legend.className = "legend";
    parts.forEach(function (p, j) {
      var sw = document.createElement("span");
      sw.className = "sw"; sw.style.background = colors[j];
      legend.appendChild(sw);
      legend.appendChild(document.createTextNode(" " + (p === "all" ? "all parameters" : p + " half") + "   "));
    });
    host.appendChild(svg);
    host.appendChild(legend);
  }

  function wireCopy() {
    document.querySelectorAll("button.copy").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var src = document.getElementById(btn.getAttribute("data-copy"));
        if (!src || !navigator.clipboard) return;
        navigator.clipboard.writeText(src.textContent).then(function () {
          btn.textContent = "Copied";
          setTimeout(function () { btn.textContent = "Copy"; }, 1500);
        });
      });
    });
  }

  fillFacts();
  renderTable();
  renderShare();
  wireCopy();
})();

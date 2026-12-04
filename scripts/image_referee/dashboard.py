"""Live local HTML dashboard for monitoring Halo Image Referee HF Jobs & training runs.

Usage:
    python3 scripts/image_referee/dashboard.py --port 8765
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_FILE = REPO_ROOT / "experiments" / "runs.json"

STAGE_RE = re.compile(r"^=== (\d+)/(\d+)\s+(.+?)\s+===$")
EVAL_LINE_RE = re.compile(
    r"^\[(\d+)/(\d+)\]\s+gold=(\w+)\s+pred=(\w+)\s+correct=(True|False)\s+parsed=(True|False)"
)
SUMMARY_RE = re.compile(
    r"Summary:\s+pairwise_accuracy=([0-9.]+)\s+\((\d+)/(\d+)\),\s+parse_rate=([0-9.]+),\s+pred_left_rate=([0-9.]+)"
)
DICT_LOG_RE = re.compile(r"\{['\"]loss['\"]:[^}]+\}")


def run_hf_json(args: list[str], timeout: int = 15) -> tuple[bool, object]:
    try:
        proc = subprocess.run(
            ["hf", *args, "--format", "json"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            return False, proc.stderr.strip() or proc.stdout.strip()
        return True, json.loads(proc.stdout)
    except Exception as exc:
        return False, str(exc)


def fetch_job_logs(job_id: str, tail: int = 400) -> str:
    try:
        proc = subprocess.run(
            ["hf", "jobs", "logs", "--tail", str(tail), job_id],
            capture_output=True,
            text=True,
            timeout=20,
        )
        return proc.stdout if proc.returncode == 0 else (proc.stderr or proc.stdout)
    except Exception as exc:
        return f"[dashboard error fetching logs: {exc}]"


def parse_logs(log_text: str) -> dict:
    stages: list[dict] = []
    current_stage = "Initializing"
    loss_points: list[dict] = []
    eval_phases: list[dict] = []
    active_eval: dict | None = None

    for raw_line in log_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        m_stage = STAGE_RE.match(line)
        if m_stage:
            idx, total, title = int(m_stage.group(1)), int(m_stage.group(2)), m_stage.group(3)
            current_stage = f"{idx}/{total} {title}"
            stages.append({"index": idx, "total": total, "title": title})
            if "Evaluating" in title:
                active_eval = {
                    "label": title,
                    "seen": 0,
                    "total": 0,
                    "correct": 0,
                    "parsed": 0,
                    "pred_left": 0,
                    "summary": None,
                }
                eval_phases.append(active_eval)
            continue

        m_eval = EVAL_LINE_RE.match(line)
        if m_eval:
            if active_eval is None:
                active_eval = {
                    "label": "Evaluation",
                    "seen": 0,
                    "total": int(m_eval.group(2)),
                    "correct": 0,
                    "parsed": 0,
                    "pred_left": 0,
                    "summary": None,
                }
                eval_phases.append(active_eval)
            active_eval["seen"] = int(m_eval.group(1))
            active_eval["total"] = int(m_eval.group(2))
            if m_eval.group(5) == "True":
                active_eval["correct"] += 1
            if m_eval.group(6) == "True":
                active_eval["parsed"] += 1
                if m_eval.group(4) == "left":
                    active_eval["pred_left"] += 1
            continue

        m_sum = SUMMARY_RE.search(line)
        if m_sum and active_eval is not None:
            active_eval["summary"] = {
                "pairwise_accuracy": float(m_sum.group(1)),
                "correct": int(m_sum.group(2)),
                "total": int(m_sum.group(3)),
                "parse_rate": float(m_sum.group(4)),
                "pred_left_rate": float(m_sum.group(5)),
            }
            continue

        m_dict = DICT_LOG_RE.search(line)
        if m_dict:
            try:
                rec = ast.literal_eval(m_dict.group(0))
                if isinstance(rec, dict) and "loss" in rec:
                    loss_points.append(
                        {
                            "step": len(loss_points) + 1,
                            "loss": float(rec["loss"]),
                            "grad_norm": float(rec["grad_norm"]) if "grad_norm" in rec else None,
                            "lr": float(rec["learning_rate"]) if "learning_rate" in rec else None,
                        }
                    )
            except Exception:
                pass

    return {
        "current_stage": current_stage,
        "stages": stages,
        "loss_points": loss_points,
        "eval_phases": eval_phases,
        "tail": "\n".join(log_text.splitlines()[-120:]),
    }


def load_runs_state() -> dict:
    if RUNS_FILE.exists():
        try:
            return json.loads(RUNS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"budget_gpu_hours": 10.0, "track": "ft-mistral", "base_model": "", "runs": []}


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Halo Image Referee — Live Monitor</title>
<style>
  :root {
    --bg: #0d1117; --panel: #161b22; --border: #30363d; --text: #e6edf3;
    --muted: #8b949e; --accent: #58a6ff; --green: #3fb950; --red: #f85149; --yellow: #d29922;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: var(--bg); color: var(--text); padding: 20px; }
  header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
           gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 18px; }
  h1 { margin: 0; font-size: 20px; letter-spacing: -0.01em; }
  .sub { color: var(--muted); font-size: 13px; margin-top: 3px; }
  .controls { display: flex; gap: 10px; align-items: center; }
  select, button { background: var(--panel); color: var(--text); border: 1px solid var(--border);
                   border-radius: 6px; padding: 6px 12px; font-size: 13px; cursor: pointer; }
  button:hover { border-color: var(--accent); }
  .badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }
  .RUNNING { background: rgba(88,166,255,0.18); color: var(--accent); }
  .COMPLETED { background: rgba(63,185,80,0.18); color: var(--green); }
  .ERROR, .CANCELED { background: rgba(248,81,73,0.18); color: var(--red); }
  .SCHEDULING { background: rgba(210,153,34,0.18); color: var(--yellow); }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-bottom: 16px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
  .kpi-label { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi-val { font-size: 26px; font-weight: 700; margin-top: 6px; }
  .kpi-sub { color: var(--muted); font-size: 12px; margin-top: 4px; }
  .two-col { display: grid; grid-template-columns: 1.3fr 1fr; gap: 14px; margin-bottom: 16px; }
  @media (max-width: 960px) { .two-col { grid-template-columns: 1fr; } }
  .progress-bar { width: 100%; height: 8px; background: #21262d; border-radius: 99px; overflow: hidden; margin-top: 8px; }
  .progress-fill { height: 100%; background: linear-gradient(90deg, #58a6ff, #3fb950); transition: width 0.4s; }
  svg { width: 100%; height: 220px; display: block; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; }
  pre { background: #0a0d12; border: 1px solid var(--border); border-radius: 8px; padding: 12px;
        font-size: 12px; line-height: 1.45; max-height: 360px; overflow: auto; white-space: pre-wrap; margin: 0; }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }
</style>
</head>
<body>
<header>
  <div>
    <h1>⚪ Halo Image Referee — Live Training &amp; Eval Monitor</h1>
    <div class="sub" id="metaLine">Loading jobs…</div>
  </div>
  <div class="controls">
    <select id="jobSelect"></select>
    <span id="statusBadge" class="badge">—</span>
    <button onclick="refreshAll()">↻ Refresh</button>
  </div>
</header>

<div class="grid">
  <div class="card">
    <div class="kpi-label">Current Stage</div>
    <div class="kpi-val" style="font-size:17px" id="stageVal">—</div>
    <div class="kpi-sub" id="elapsedVal">—</div>
  </div>
  <div class="card">
    <div class="kpi-label">Base Eval Accuracy</div>
    <div class="kpi-val" id="baseAccVal">—</div>
    <div class="kpi-sub" id="baseSubVal">Waiting for eval…</div>
  </div>
  <div class="card">
    <div class="kpi-label">Trained Eval Accuracy</div>
    <div class="kpi-val" id="trainedAccVal">—</div>
    <div class="kpi-sub" id="trainedSubVal">Waiting for post-train eval…</div>
  </div>
  <div class="card">
    <div class="kpi-label">Latest Train Loss</div>
    <div class="kpi-val" id="lossVal">—</div>
    <div class="kpi-sub" id="lossSubVal">0 steps logged</div>
  </div>
  <div class="card">
    <div class="kpi-label">Compute Budget (10h cap)</div>
    <div class="kpi-val" id="budgetVal">—</div>
    <div class="progress-bar"><div class="progress-fill" id="budgetBar" style="width:0%"></div></div>
    <div class="kpi-sub" id="budgetSubVal">Auto-check every 20 min</div>
  </div>
</div>

<div class="two-col">
  <div class="card">
    <div class="kpi-label" style="margin-bottom:8px">Training Loss Curve</div>
    <svg id="lossSvg" viewBox="0 0 600 220"></svg>
  </div>
  <div class="card">
    <div class="kpi-label" style="margin-bottom:8px">Experiment Runs</div>
    <table>
      <thead><tr><th>Run</th><th>Status</th><th>GPUh</th><th>Base</th><th>Trained</th></tr></thead>
      <tbody id="runsBody"></tbody>
    </table>
  </div>
</div>

<div class="card">
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
    <div class="kpi-label">Live Log Tail</div>
    <div class="kpi-sub" id="hfLink"></div>
  </div>
  <pre id="logPre">Loading logs…</pre>
</div>

<script>
let selectedJobId = null;

function fmtPct(v) { return (v === null || v === undefined) ? "—" : (v * 100).toFixed(1) + "%"; }

function drawLossChart(points) {
  const svg = document.getElementById("lossSvg");
  if (!points || points.length === 0) {
    svg.innerHTML = '<text x="300" y="110" text-anchor="middle" fill="#8b949e" font-size="13">No Halo training steps logged yet…</text>';
    return;
  }
  const padL = 44, padR = 16, padT = 16, padB = 28, W = 600, H = 220;
  const xs = points.map(p => p.step), ys = points.map(p => p.loss);
  const minX = Math.min(...xs), maxX = Math.max(...xs, minX + 1);
  const minY = Math.min(...ys) * 0.92, maxY = Math.max(...ys) * 1.08 + 1e-6;
  const sx = x => padL + ((x - minX) / (maxX - minX)) * (W - padL - padR);
  const sy = y => H - padB - ((y - minY) / (maxY - minY)) * (H - padT - padB);
  const path = points.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.step).toFixed(1)},${sy(p.loss).toFixed(1)}`).join(" ");
  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const v = minY + (i / 4) * (maxY - minY);
    const y = sy(v).toFixed(1);
    grid += `<line x1="${padL}" y1="${y}" x2="${W-padR}" y2="${y}" stroke="#21262d" />`;
    grid += `<text x="${padL-6}" y="${Number(y)+4}" text-anchor="end" fill="#8b949e" font-size="11">${v.toFixed(2)}</text>`;
  }
  const dots = points.map(p => `<circle cx="${sx(p.step).toFixed(1)}" cy="${sy(p.loss).toFixed(1)}" r="3" fill="#58a6ff"><title>step ${p.step}: loss=${p.loss.toFixed(4)}</title></circle>`).join("");
  svg.innerHTML = grid + `<path d="${path}" fill="none" stroke="#58a6ff" stroke-width="2.2" />` + dots +
    `<text x="${W/2}" y="${H-6}" text-anchor="middle" fill="#8b949e" font-size="11">Step (1 .. ${maxX})</text>`;
}

async function refreshAll() {
  const qs = selectedJobId ? `?job_id=${encodeURIComponent(selectedJobId)}` : "";
  const resp = await fetch("/api/status" + qs);
  const data = await resp.json();

  const sel = document.getElementById("jobSelect");
  const jobs = data.jobs || [];
  if (sel.options.length !== jobs.length) {
    sel.innerHTML = jobs.map(j => `<option value="${j.id}">${j.name || j.id} (${j.status?.stage || "?"})</option>`).join("");
  }
  if (data.active_job) {
    selectedJobId = data.active_job.id;
    sel.value = selectedJobId;
    const st = data.active_job.status?.stage || "UNKNOWN";
    const badge = document.getElementById("statusBadge");
    badge.textContent = st;
    badge.className = "badge " + st;
    const secs = data.active_job.durations?.running_secs || 0;
    document.getElementById("elapsedVal").textContent = `${data.active_job.flavor || "h200"} · ${(secs/60).toFixed(1)} min elapsed`;
    document.getElementById("hfLink").innerHTML = `<a href="${data.active_job.url}" target="_blank">Open on Hugging Face ↗</a>`;
    document.getElementById("metaLine").textContent = `Track: ${data.state.track} · Model: ${data.state.base_model} · Updated ${new Date().toLocaleTimeString()}`;
  }

  const parsed = data.parsed || {};
  document.getElementById("stageVal").textContent = parsed.current_stage || "—";

  const evals = parsed.eval_phases || [];
  const baseEval = evals[0];
  const trainedEval = evals[1];
  if (baseEval) {
    const acc = baseEval.summary ? baseEval.summary.pairwise_accuracy : (baseEval.seen ? baseEval.correct / baseEval.seen : null);
    const left = baseEval.summary ? baseEval.summary.pred_left_rate : (baseEval.parsed ? baseEval.pred_left / baseEval.parsed : null);
    document.getElementById("baseAccVal").textContent = fmtPct(acc);
    document.getElementById("baseSubVal").textContent = `${baseEval.correct}/${baseEval.seen || baseEval.total} · parse ${fmtPct(baseEval.seen ? baseEval.parsed/baseEval.seen : null)} · left ${fmtPct(left)}`;
  } else {
    document.getElementById("baseAccVal").textContent = "—";
    document.getElementById("baseSubVal").textContent = "Waiting for eval…";
  }
  if (trainedEval) {
    const acc = trainedEval.summary ? trainedEval.summary.pairwise_accuracy : (trainedEval.seen ? trainedEval.correct / trainedEval.seen : null);
    const left = trainedEval.summary ? trainedEval.summary.pred_left_rate : (trainedEval.parsed ? trainedEval.pred_left / trainedEval.parsed : null);
    document.getElementById("trainedAccVal").textContent = fmtPct(acc);
    document.getElementById("trainedSubVal").textContent = `${trainedEval.correct}/${trainedEval.seen || trainedEval.total} · parse ${fmtPct(trainedEval.seen ? trainedEval.parsed/trainedEval.seen : null)} · left ${fmtPct(left)}`;
  } else {
    document.getElementById("trainedAccVal").textContent = "—";
    document.getElementById("trainedSubVal").textContent = "Waiting for post-train eval…";
  }

  const pts = parsed.loss_points || [];
  if (pts.length > 0) {
    const last = pts[pts.length - 1];
    document.getElementById("lossVal").textContent = last.loss.toFixed(4);
    document.getElementById("lossSubVal").textContent = `Step ${last.step}` + (last.grad_norm !== null ? ` · grad_norm ${last.grad_norm.toFixed(2)}` : "");
  } else {
    document.getElementById("lossVal").textContent = "—";
    document.getElementById("lossSubVal").textContent = "0 steps logged";
  }
  drawLossChart(pts);

  const totalHrs = data.total_gpu_hours || 0;
  const capHrs = data.state?.budget_gpu_hours || 10.0;
  document.getElementById("budgetVal").textContent = `${totalHrs.toFixed(2)} / ${capHrs.toFixed(0)}h`;
  document.getElementById("budgetBar").style.width = `${Math.min(100, (totalHrs / capHrs) * 100)}%`;

  const runs = data.state?.runs || [];
  document.getElementById("runsBody").innerHTML = runs.slice().reverse().map(r =>
    `<tr><td><a href="#" onclick="selectJob('${r.id}');return false">${r.name}</a></td>` +
    `<td><span class="badge ${r.status}">${r.status}</span></td>` +
    `<td>${(r.gpu_hours || 0).toFixed(2)}</td>` +
    `<td>${fmtPct(r.base_acc)}</td><td>${fmtPct(r.trained_acc)}</td></tr>`
  ).join("") || '<tr><td colspan="5" style="color:#8b949e">No logged runs yet</td></tr>';

  const pre = document.getElementById("logPre");
  pre.textContent = parsed.tail || "No logs yet…";
  pre.scrollTop = pre.scrollHeight;
}

function selectJob(id) { selectedJobId = id; refreshAll(); }
document.getElementById("jobSelect").addEventListener("change", e => { selectedJobId = e.target.value; refreshAll(); });

refreshAll();
setInterval(refreshAll, 10000);
</script>
</body>
</html>
"""


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return

    def do_GET(self) -> None:
        parsed_url = urlparse(self.path)
        if parsed_url.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed_url.path == "/api/status":
            qs = parse_qs(parsed_url.query)
            req_id = qs.get("job_id", [None])[0]
            ok, jobs_raw = run_hf_json(["jobs", "ls", "-a", "--limit", "20"])
            jobs = jobs_raw if (ok and isinstance(jobs_raw, list)) else []
            active_job = None
            if req_id:
                active_job = next((j for j in jobs if j.get("id") == req_id), None)
            if active_job is None and jobs:
                active_job = jobs[0]

            parsed_logs = {}
            if active_job and active_job.get("id"):
                owner = (active_job.get("owner") or {}).get("name", "jschoormans")
                full_id = f"{owner}/{active_job['id']}"
                logs = fetch_job_logs(full_id, tail=400)
                parsed_logs = parse_logs(logs)

            total_secs = sum((j.get("durations") or {}).get("running_secs", 0) or 0 for j in jobs)
            payload = {
                "jobs": jobs,
                "active_job": active_job,
                "parsed": parsed_logs,
                "state": load_runs_state(),
                "total_gpu_hours": total_secs / 3600.0,
            }
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_response(404)
        self.end_headers()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live local dashboard for Halo Image Referee HF Jobs.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"Halo Image Referee dashboard running at http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

"""Generate clean Markdown and standalone HTML scorecards from eval run records."""

from __future__ import annotations

import html
from typing import Any


def _pct(val: float) -> str:
    return f"{val * 100:.1f}%"


def render_markdown_report(record: dict[str, Any]) -> str:
    if "case_deltas" in record:
        return _render_comparison_markdown(record)

    s = record["summary"]
    lines = [
        f"# Support Machine Evals — {record['label']}",
        "",
        f"- **Backend:** `{record['backend']}`",
        f"- **Skill:** `{record['skill_path'] or 'none (baseline)'}`"
        + (f" (`sha256:{record['skill_sha256']}`)" if record.get("skill_sha256") else ""),
        f"- **Versioned Judge:** `{record['judge']['id']}` (`sha256:{record['judge']['sha256']}`, model `{record['judge']['model']}`)",
        f"- **Timestamp:** `{record['timestamp_utc']}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Cases | {s['cases']} ({s['trials_per_case']} trials each) |",
        f"| Function check pass rate | {_pct(s['check_pass_rate'])} |",
        f"| Versioned judge pass rate | {_pct(s['judge_pass_rate'])} |",
        f"| Combined pass rate | {_pct(s['combined_pass_rate'])} |",
        f"| Judge vs. check disagreements | {s['judge_check_disagreements']} / {s['total_trials']} |",
    ]
    for metric_name, metric_val in s["metrics"].items():
        lines.append(f"| `{metric_name}` | {_pct(metric_val)} |")

    lines.extend([
        "",
        "## Per-case breakdown",
        "",
        "| ID | Category | Checks | Judge | Combined | pass@1 | Disagreements |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    t = s["trials_per_case"]
    for c in record["cases"]:
        dis = sum(1 for tr in c["trials"] if tr["judge"]["disagrees_with_checks"])
        lines.append(
            f"| `{c['id']}` | {c['category']} | {c['check_pass_count']}/{t} | "
            f"{c['judge_pass_count']}/{t} | {c['combined_pass_count']}/{t} | "
            f"{_pct(c['metrics']['pass@1'])} | {dis} |"
        )
    lines.append("")
    return "\n".join(lines)


def _render_comparison_markdown(comp: dict[str, Any]) -> str:
    bs = comp["baseline_summary"]
    cs = comp["candidate_summary"]
    lines = [
        f"# Support Machine Evals — {comp['baseline_label']} vs. {comp['candidate_label']}",
        "",
        f"- **Baseline:** `{comp['baseline']['backend']}` (skill: `{comp['baseline']['skill_path'] or 'none'}`)",
        f"- **Candidate:** `{comp['candidate']['backend']}` (skill: `{comp['candidate']['skill_path'] or 'none'}`)",
        f"- **Judge:** `{comp['candidate']['judge']['id']}` (`sha256:{comp['candidate']['judge']['sha256']}`)",
        "",
        "## Headline Delta",
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "|---|---:|---:|---:|",
    ]
    for metric_name in bs["metrics"]:
        bv = bs["metrics"][metric_name]
        cv = cs["metrics"].get(metric_name, 0.0)
        delta = (cv - bv) * 100
        sign = "+" if delta >= 0 else ""
        lines.append(f"| `{metric_name}` | {_pct(bv)} | {_pct(cv)} | {sign}{delta:.1f} pp |")

    lines.extend([
        "",
        f"Improved: **{comp['improved_cases']}** · Regressed: **{comp['regressed_cases']}** · Unchanged: **{comp['unchanged_cases']}**",
        "",
        "## Per-case pass@1 delta",
        "",
        "| ID | Category | Baseline | Candidate | Delta |",
        "|---|---|---:|---:|---:|",
    ])
    for d in comp["case_deltas"]:
        delta = d["delta_pass@1"] * 100
        sign = "+" if delta >= 0 else ""
        lines.append(
            f"| `{d['id']}` | {d['category']} | {_pct(d['baseline_pass@1'])} | {_pct(d['candidate_pass@1'])} | {sign}{delta:.1f} pp |"
        )
    lines.append("")
    return "\n".join(lines)


def render_html_report(record: dict[str, Any]) -> str:
    """Render a self-contained static HTML scorecard (zero external assets)."""
    is_comp = "case_deltas" in record
    primary = record["candidate"] if is_comp else record
    s = primary["summary"]
    title = (
        f"Support Machine Evals — {record['baseline_label']} vs {record['candidate_label']}"
        if is_comp
        else f"Support Machine Evals — {record['label']}"
    )

    metric_cards = []
    for k, v in s["metrics"].items():
        delta_html = ""
        if is_comp:
            bv = record["baseline_summary"]["metrics"].get(k, 0.0)
            diff = (v - bv) * 100
            cls = "pos" if diff > 0 else ("neg" if diff < 0 else "flat")
            sign = "+" if diff >= 0 else ""
            delta_html = f'<div class="delta {cls}">{sign}{diff:.1f} pp vs baseline ({_pct(bv)})</div>'
        metric_cards.append(
            f'<div class="card"><div class="label">{html.escape(k)}</div>'
            f'<div class="value">{_pct(v)}</div>{delta_html}</div>'
        )

    rows = []
    base_map = {c["id"]: c for c in record["baseline"]["cases"]} if is_comp else {}
    t = s["trials_per_case"]
    for c in primary["cases"]:
        t0 = c["trials"][0]
        chk = t0["function_check"]
        jdg = t0["judge"]
        status_cls = "pass" if c["combined_pass_count"] == t else ("partial" if c["combined_pass_count"] > 0 else "fail")
        base_cell = ""
        if is_comp:
            bc = base_map.get(c["id"])
            bp = _pct(bc["metrics"]["pass@1"]) if bc else "—"
            base_cell = f"<td>{bp}</td>"
        rows.append(
            f"""<tr class="{status_cls}">
              <td><code>{html.escape(c['id'])}</code></td>
              <td>{html.escape(c['category'])}</td>
              <td>
                <details>
                  <summary>{html.escape(c['prompt'])}</summary>
                  <p><strong>Expected:</strong> {html.escape(c['expected_output'])}</p>
                  <p><strong>Trial 1 response:</strong> {html.escape(t0['response'])}</p>
                  <p><strong>Matched concepts:</strong> {html.escape(', '.join(chk['matched_concepts']) or 'none')}</p>
                  <p><strong>Missed concepts:</strong> {html.escape(', '.join(chk['missed_concepts']) or 'none')}</p>
                  <p><strong>Triggered traps:</strong> {html.escape(', '.join(chk['triggered_traps']) or 'none')}</p>
                  <p><strong>Judge ({html.escape(jdg['judge_id'])} / {html.escape(jdg['judge_sha256'])}):</strong>
                    {jdg['total_score']}/{jdg['max_score']} — {html.escape(jdg['rationale'])}</p>
                </details>
              </td>
              {base_cell}
              <td>{c['check_pass_count']}/{t}</td>
              <td>{c['judge_pass_count']}/{t}</td>
              <td><strong>{_pct(c['metrics']['pass@1'])}</strong></td>
            </tr>"""
        )

    base_th = "<th>Baseline pass@1</th>" if is_comp else ""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{ --bg:#0d1117; --card:#161b22; --fg:#e6edf3; --mut:#8b949e; --line:#30363d; --ok:#3fb950; --warn:#d29922; --bad:#f85149; --acc:#58a6ff; }}
@media (prefers-color-scheme: light) {{ :root {{ --bg:#fff; --card:#f6f8fa; --fg:#1f2328; --mut:#57606a; --line:#d0d7de; --ok:#1a7f37; --warn:#9a6700; --bad:#cf222e; --acc:#0969da; }} }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:14px/1.55 ui-sans-serif,system-ui,-apple-system,sans-serif; }}
main {{ max-width:1040px; margin:0 auto; padding:2rem 1.25rem 4rem; }}
h1 {{ margin:0 0 .4rem; font-size:1.65rem; }}
.meta {{ color:var(--mut); margin-bottom:1.5rem; font-size:.9rem; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:.85rem; margin:1.25rem 0 2rem; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:.9rem 1rem; }}
.card .label {{ color:var(--mut); font-size:.8rem; text-transform:uppercase; letter-spacing:.04em; }}
.card .value {{ font-size:1.7rem; font-weight:700; margin-top:.2rem; }}
.delta {{ font-size:.8rem; margin-top:.2rem; }}
.delta.pos {{ color:var(--ok); }} .delta.neg {{ color:var(--bad); }} .delta.flat {{ color:var(--mut); }}
table {{ width:100%; border-collapse:collapse; }}
th, td {{ text-align:left; padding:.65rem .6rem; border-bottom:1px solid var(--line); vertical-align:top; }}
th {{ color:var(--mut); font-weight:600; font-size:.8rem; text-transform:uppercase; }}
tr.pass td:first-child code {{ color:var(--ok); }}
tr.partial td:first-child code {{ color:var(--warn); }}
tr.fail td:first-child code {{ color:var(--bad); }}
summary {{ cursor:pointer; color:var(--fg); }}
details p {{ margin:.45rem 0; color:var(--mut); font-size:.88rem; }}
</style>
</head>
<body>
<main>
  <h1>{html.escape(title)}</h1>
  <div class="meta">
    Backend: <code>{html.escape(primary['backend'])}</code> ·
    Judge: <code>{html.escape(primary['judge']['id'])}</code> (<code>sha256:{html.escape(primary['judge']['sha256'])}</code>, <code>{html.escape(primary['judge']['model'])}</code>) ·
    Disagreements (judge vs checks): <strong>{s['judge_check_disagreements']}/{s['total_trials']}</strong>
  </div>
  <div class="grid">{''.join(metric_cards)}</div>
  <table>
    <thead><tr><th>ID</th><th>Category</th><th>Case &amp; Evidence</th>{base_th}<th>Checks</th><th>Judge</th><th>pass@1</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
</main>
</body>
</html>
"""

"""Traceability matrix as an Excel workbook or a single self-contained HTML page."""

import io
from datetime import UTC, datetime
from html import escape

from tca.core.traceability import TraceLink, TraceMatrix

STATUS_LABEL = {
    "passed": "Passed",
    "failed": "Failed",
    "error": "Error",
    "needs_review": "Needs review",
    "manual_check": "Manual check",
    "skipped": "Skipped",
    "not_run": "Not run",
}


def _cell_text(link: TraceLink) -> str:
    if link.source == "suggested":
        return f"? {round((link.score or 0) * 100)}%"
    mark = "✓" if link.source == "tms" else "✓ accepted"
    return f"{mark} (doubtful)" if link.doubtful else mark


def _status(s: str | None) -> str:
    return STATUS_LABEL.get(s or "", "") if s else ""


def to_xlsx(matrix: TraceMatrix, project: str) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    fills = {
        "tms": PatternFill("solid", fgColor="CDEBD6"),
        "accepted": PatternFill("solid", fgColor="CFE2F7"),
        "suggested": PatternFill("solid", fgColor="FBEFC7"),
        "gap": PatternFill("solid", fgColor="F6D3D3"),
    }
    bold = Font(bold=True)
    by_cell = {(lk.requirement, lk.case): lk for lk in matrix.links}

    wb = Workbook()
    ws = wb.active
    ws.title = "Matrix"
    head = ["Requirement", "Title", "Priority", "Covered", *[c.id for c in matrix.cases]]
    ws.append(head)
    for col in range(1, len(head) + 1):
        ws.cell(row=1, column=col).font = bold
    for col in range(5, len(head) + 1):
        ws.cell(row=1, column=col).alignment = Alignment(text_rotation=90, horizontal="center")
        ws.column_dimensions[get_column_letter(col)].width = 7
    for r in matrix.requirements:
        cells = [by_cell.get((r.key, c.id)) for c in matrix.cases]
        ws.append(
            [
                r.key,
                r.title,
                r.priority.value if r.priority else "",
                "yes" if r.covered else "NO",
                *[_cell_text(lk) if lk else "" for lk in cells],
            ]
        )
        row = ws.max_row
        if not r.covered:
            ws.cell(row=row, column=4).fill = fills["gap"]
        for k, lk in enumerate(cells, start=5):
            if lk:
                ws.cell(row=row, column=k).fill = fills[lk.source]
                ws.cell(row=row, column=k).alignment = Alignment(horizontal="center")
    ws.column_dimensions["A"].width = 12
    ws.column_dimensions["B"].width = 48
    ws.freeze_panes = "E2"

    titles = {c.id: c for c in matrix.cases}
    req_titles = {r.key: r.title for r in matrix.requirements}
    links = wb.create_sheet("Links")
    links.append(
        ["Requirement", "Requirement title", "Test case", "Test case title", "Source", "Score", "Doubtful", "Last run"]
    )  # fmt: skip
    for lk in matrix.links:
        c = titles[lk.case]
        links.append(
            [
                lk.requirement,
                req_titles[lk.requirement],
                lk.case,
                c.title,
                lk.source,
                lk.score,
                "yes" if lk.doubtful else "",
                _status(c.status),
            ]
        )
    for col in range(1, 9):
        links.cell(row=1, column=col).font = bold
    for col, width in zip("ABCDEFGH", [12, 44, 10, 44, 11, 8, 9, 13], strict=True):
        links.column_dimensions[col].width = width

    gaps = wb.create_sheet("Gaps")
    gaps.append(["Kind", "ID", "Title"])
    for col in range(1, 4):
        gaps.cell(row=1, column=col).font = bold
    for r in matrix.requirements:
        if not r.covered:
            gaps.append(["Requirement without tests", r.key, r.title])
    linked = {lk.case for lk in matrix.links if lk.source != "suggested"}
    for c in matrix.cases:
        if c.id not in linked:
            gaps.append(["Test case without requirement", c.id, c.title])
    gaps.column_dimensions["A"].width = 30
    gaps.column_dimensions["C"].width = 60

    info = wb.create_sheet("About")
    info.append(["Project", project])
    info.append(["Exported", datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")])
    info.append(["Linker", matrix.linker])
    info.append(["Legend", "✓ TMS reference · ✓ accepted: accepted in review · ? n%: suggested"])
    info.column_dimensions["A"].width = 12
    info.column_dimensions["B"].width = 80

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


HTML_STYLE = """
:root { --bg:#fff; --fg:#1b1b1f; --muted:#5f6368; --line:#dadce0; --tms:#cdebd6;
  --acc:#cfe2f7; --sug:#fbefc7; --gap:#f6d3d3; }
@media (prefers-color-scheme: dark) { :root { --bg:#16171a; --fg:#e8e8ea; --muted:#a0a3a8;
  --line:#33353a; --tms:#1f4a2e; --acc:#1d3a5c; --sug:#4d4115; --gap:#5a2323; } }
body { background:var(--bg); color:var(--fg); font:14px/1.45 system-ui, sans-serif;
  margin:24px 16px; }
h1 { font-size:20px; margin:0 0 4px; } p { color:var(--muted); margin:0 0 16px; }
.wrap { overflow-x:auto; } table { border-collapse:collapse; }
th, td { border:1px solid var(--line); padding:4px 6px; text-align:center; white-space:nowrap; }
th.case { writing-mode:vertical-rl; transform:rotate(180deg); font-weight:500; }
td.req { text-align:left; } td.title { text-align:left; white-space:normal; min-width:240px; }
.tms { background:var(--tms); } .accepted { background:var(--acc); }
.suggested { background:var(--sug); } .gap { background:var(--gap); }
.legend span { display:inline-block; padding:0 6px; margin-right:8px; border-radius:3px; }
"""


def to_html(matrix: TraceMatrix, project: str) -> str:
    by_cell = {(lk.requirement, lk.case): lk for lk in matrix.links}
    s = matrix.summary
    head = "".join(
        f'<th class="case" title="{escape(c.title)}">{escape(c.id)}</th>' for c in matrix.cases
    )
    rows = []
    for r in matrix.requirements:
        cells = []
        for c in matrix.cases:
            lk = by_cell.get((r.key, c.id))
            if lk is None:
                cells.append("<td></td>")
                continue
            tip = f"{c.id} {c.title}" + (f" · last run: {_status(c.status)}" if c.status else "")
            cells.append(
                f'<td class="{lk.source}" title="{escape(tip)}">{escape(_cell_text(lk))}</td>'
            )
        gap = "" if r.covered else ' class="gap"'
        rows.append(
            f'<tr><td class="req"><b>{escape(r.key)}</b></td>'
            f'<td class="title">{escape(r.title)}</td>'
            f"<td>{escape(r.priority.value if r.priority else '')}</td>"
            f"<td{gap}>{'yes' if r.covered else 'no'}</td>{''.join(cells)}</tr>"
        )
    when = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Traceability: {escape(project)}</title><style>{HTML_STYLE}</style></head>
<body>
<h1>Traceability matrix: {escape(project)}</h1>
<p>{s.covered} of {s.requirements} requirements covered ({s.covered_with_suggestions} with
suggestions) · {s.suggested_links} suggested links · {s.doubtful_links} doubtful ·
exported {when}</p>
<p class="legend"><span class="tms">✓ TMS reference</span><span class="accepted">✓ accepted
in review</span><span class="suggested">? suggested by the linker</span><span class="gap">no
tests</span></p>
<div class="wrap"><table>
<thead><tr><th>Requirement</th><th>Title</th><th>Priority</th><th>Covered</th>{head}</tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
</body></html>
"""

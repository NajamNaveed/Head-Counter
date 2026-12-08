"""Printable count slip for a saved doorway sheet."""

from __future__ import annotations

from html import escape
from pathlib import Path
import base64
import os
import webbrowser

from door_counter.batches import BatchSheet
from door_counter import clock

ROOT = Path(__file__).resolve().parent.parent
SLIP_DIR = ROOT / "data" / "slips"


def render_slip(batch: BatchSheet) -> str:
    """Return a self-contained HTML slip for this sheet."""
    people = _people(batch.events)
    rows = _rows(batch.events)
    inside = max(0, int(batch.entered) - int(batch.exited))
    stored = len(batch.events)
    movements = int(batch.entered) + int(batch.exited)
    note = ""
    if movements > stored:
        note = (
            "The register lists the latest stored crossings. "
            "The In and Out totals above are the full sheet."
        )
    elif stored == 0:
        note = "No individual crossings were stored on this sheet."
    status = "Open" if batch.status == "open" else "Closed"
    closed = _pretty(batch.closed_at) if batch.closed_at else "Still open"
    return _PAGE.format(
        title=escape(f"{batch.name} · {batch.id}"),
        name=escape(batch.name or "Untitled"),
        slip_no=escape(batch.id),
        status=escape(status),
        status_class="open" if batch.status == "open" else "closed",
        started=_pretty(batch.created_at),
        closed=escape(closed),
        generated=_pretty(clock.stamp()),
        logo=_logo_markup(),
        entered=int(batch.entered),
        exited=int(batch.exited),
        inside=inside,
        people=people,
        rows=rows,
        note_block=f'<p class="note">{escape(note)}</p>' if note else "",
    )


def write_slip(batch: BatchSheet) -> Path:
    """Write the slip next to the other local records and return its path."""
    SLIP_DIR.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in batch.id)
    path = SLIP_DIR / f"{safe}.html"
    path.write_text(render_slip(batch), encoding="utf-8")
    return path


def open_slip(path: Path) -> None:
    """Open the slip in the default browser."""
    target = Path(path).resolve()
    if os.name == "nt":
        os.startfile(target)  # type: ignore[attr-defined]
        return
    webbrowser.open(target.as_uri())


def _people(events: list[dict]) -> str:
    grouped: dict[int, dict[str, int | str]] = {}
    order: list[int] = []
    for event in events:
        track = int(event.get("track_id") or 0)
        if track not in grouped:
            grouped[track] = {"in": 0, "out": 0, "first": str(event.get("at") or "")}
            order.append(track)
        direction = str(event.get("direction") or "")
        if direction == "in":
            grouped[track]["in"] = int(grouped[track]["in"]) + 1
        elif direction == "out":
            grouped[track]["out"] = int(grouped[track]["out"]) + 1
    if not order:
        return '<tr><td colspan="4" class="empty">No people on this sheet.</td></tr>'
    lines: list[str] = []
    for index, track in enumerate(order, start=1):
        item = grouped[track]
        lines.append(
            "<tr>"
            f"<td>{index}</td>"
            f"<td>Person {track}</td>"
            f"<td class=\"in\">{int(item['in'])}</td>"
            f"<td class=\"out\">{int(item['out'])}</td>"
            "</tr>"
        )
    return "\n".join(lines)


def _rows(events: list[dict]) -> str:
    if not events:
        return '<tr><td colspan="4" class="empty">No crossings stored.</td></tr>'
    lines: list[str] = []
    for index, event in enumerate(events, start=1):
        direction = str(event.get("direction") or "")
        label = "In" if direction == "in" else "Out" if direction == "out" else escape(direction or "—")
        style = "in" if direction == "in" else "out"
        track = int(event.get("track_id") or 0)
        lines.append(
            "<tr>"
            f"<td>{index}</td>"
            f"<td>{_pretty(str(event.get('at') or ''), seconds=True)}</td>"
            f"<td class=\"{style}\">{label}</td>"
            f"<td>Person {track}</td>"
            "</tr>"
        )
    return "\n".join(lines)


def _logo_markup() -> str:
    """The company logo, embedded so a saved or printed slip needs no other file."""
    try:
        data = base64.b64encode((ROOT / "branding" / "digitalsofts-logo.png").read_bytes()).decode("ascii")
    except OSError:
        return '<p class="brand">Digital Head Counter</p>'
    return f'<img class="logo" alt="DigitalSofts (Private Limited)" src="data:image/png;base64,{data}">'


def _pretty(stamp: str | None, seconds: bool = False) -> str:
    if not stamp:
        return "—"
    return escape(clock.date_time_12(stamp, seconds=seconds))


_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Digital Head Counter · {title}</title>
<style>
  :root {{
    --ink: #1a1a1a;
    --muted: #5c5c5c;
    --line: #e6dfd6;
    --paper: #f9f8f6;
    --orange: #f79633;
    --green: #2f7d4a;
    --red: #c44536;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: "Segoe UI", Inter, sans-serif;
  }}
  .sheet {{
    width: 820px;
    max-width: calc(100% - 32px);
    margin: 28px auto 48px;
    background: #fff;
    border: 1px solid var(--line);
    border-top: 8px solid var(--orange);
    padding: 36px 40px 28px;
  }}
  header {{
    display: flex;
    justify-content: space-between;
    gap: 24px;
    align-items: flex-start;
    border-bottom: 1px solid var(--line);
    padding-bottom: 18px;
  }}
  h1 {{
    margin: 0;
    font-size: 28px;
    letter-spacing: -0.03em;
  }}
  .logo {{ display: block; height: 46px; width: auto; margin: 0 0 12px; }}
  .brand {{
    margin: 0 0 4px;
    color: var(--orange);
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
  }}
  .meta {{
    text-align: right;
    color: var(--muted);
    font-size: 13px;
    line-height: 1.6;
  }}
  .meta strong {{ color: var(--ink); font-weight: 650; }}
  .badge {{
    display: inline-block;
    margin-top: 6px;
    padding: 2px 8px;
    border-radius: 99px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.04em;
  }}
  .badge.open {{ background: #e7f5ec; color: var(--green); }}
  .badge.closed {{ background: #f3f0eb; color: var(--muted); }}
  .totals {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin: 22px 0 8px;
  }}
  .total {{
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 14px 16px;
  }}
  .total span {{
    display: block;
    color: var(--muted);
    font-size: 12px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
  }}
  .total strong {{
    display: block;
    margin-top: 4px;
    font-size: 36px;
    letter-spacing: -0.04em;
  }}
  .total.in strong {{ color: var(--green); }}
  .total.out strong {{ color: var(--red); }}
  h2 {{
    margin: 26px 0 10px;
    font-size: 15px;
    letter-spacing: 0.04em;
    text-transform: uppercase;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 14px;
  }}
  th {{
    text-align: left;
    color: var(--muted);
    font-size: 12px;
    font-weight: 650;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    border-bottom: 1px solid var(--line);
    padding: 8px 8px 8px 0;
  }}
  td {{
    border-bottom: 1px solid #f3f0eb;
    padding: 9px 8px 9px 0;
  }}
  td.in, th.in {{ color: var(--green); }}
  td.out {{ color: var(--red); }}
  td.empty {{ color: var(--muted); }}
  .note {{ color: var(--muted); font-size: 13px; }}
  footer {{
    margin-top: 22px;
    color: var(--muted);
    font-size: 12px;
    display: flex;
    justify-content: space-between;
    gap: 16px;
  }}
  .print {{
    margin-top: 18px;
    background: var(--ink);
    color: #fff;
    border: 0;
    border-radius: 6px;
    padding: 8px 14px;
    font: inherit;
    cursor: pointer;
  }}
  @media print {{
    body {{ background: #fff; }}
    .sheet {{ margin: 0; border: 0; width: auto; max-width: none; }}
    .print {{ display: none; }}
  }}
</style>
</head>
<body>
  <article class="sheet">
    <header>
      <div>
        {logo}
        <h1>Count slip</h1>
        <div class="badge {status_class}">{status}</div>
      </div>
      <div class="meta">
        <div>Slip <strong>{slip_no}</strong></div>
        <div>Batch <strong>{name}</strong></div>
        <div>Started <strong>{started}</strong></div>
        <div>Closed <strong>{closed}</strong></div>
      </div>
    </header>
    <section class="totals">
      <div class="total in"><span>Persons in</span><strong>{entered}</strong></div>
      <div class="total out"><span>Persons out</span><strong>{exited}</strong></div>
      <div class="total"><span>On the inside</span><strong>{inside}</strong></div>
    </section>
    {note_block}
    <h2>People</h2>
    <table>
      <thead>
        <tr><th>No.</th><th>Person</th><th>In</th><th>Out</th></tr>
      </thead>
      <tbody>
        {people}
      </tbody>
    </table>
    <h2>Crossings</h2>
    <table>
      <thead>
        <tr><th>No.</th><th>Time</th><th>Direction</th><th>Person</th></tr>
      </thead>
      <tbody>
        {rows}
      </tbody>
    </table>
    <footer>
      <span>Generated {generated}</span>
      <span>Each line is one person crossing the doorway.</span>
    </footer>
    <button class="print" onclick="window.print()">Print slip</button>
  </article>
</body>
</html>
"""

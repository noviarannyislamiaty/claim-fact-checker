"""JSON and HTML renderings of a draft check."""
from __future__ import annotations

import html
import json

STYLE = {"SUPPORTED": ("#d6f5dd", "#1d6b2c", "✔ Supported"),
         "REFUTED": ("#fbd9d9", "#9b1c1c", "✖ Refuted"),
         "NOT ENOUGH INFO": ("#fdf0c4", "#7a5a00", "? Not enough info")}


def to_json(report: dict) -> str:
    return json.dumps(report, indent=2, ensure_ascii=False)


def to_html(report: dict, title: str = "Fact-check report") -> str:
    text = report["text"]
    parts, notes, pos, n = [], [], 0, 0
    for item in report["sentences"]:
        parts.append(html.escape(text[pos:item["start"]]))
        seg = html.escape(item["sentence"])
        v = item.get("verdict")
        if v:
            n += 1
            bg, fg, tag = STYLE[v["label"]]
            parts.append(f'<mark class="claim" style="background:{bg};color:{fg}" '
                         f'title="{html.escape(tag)} ({v["confidence"]:.2f})">{seg}<sup>[{n}] {html.escape(tag)}</sup></mark>')
            ev = v["evidence"][0] if v["evidence"] else None
            note = f'<li><b>[{n}] {html.escape(tag)}</b> (confidence {v["confidence"]:.2f}): {seg}'
            if ev:
                note += f'<br><span class="ev">Evidence {html.escape(ev["doc_id"])}: “{html.escape(ev["text"])}”</span>'
            if v.get("correction"):
                note += f'<br><span class="fix">Suggested correction: {html.escape(v["correction"]["suggested_text"])}</span>'
            notes.append(note + "</li>")
        else:
            parts.append(f'<span class="skip" title="not checked: {html.escape(item["reason"])}">{seg}</span>')
        pos = item["end"]
    parts.append(html.escape(text[pos:]))
    s = report["summary"]
    verdict = "Ready to publish" if s["publish_ready"] else "Needs edits before publishing"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:860px;margin:2rem auto;line-height:1.7;color:#191919}}
mark.claim{{padding:2px 4px;border-radius:4px}} sup{{font-size:.7em;margin-left:3px}}
.skip{{color:#666}} .ev{{color:#444}} .fix{{color:#1d4ed8}} .summary{{padding:.6rem 1rem;background:#f3f3f3;border-radius:6px}}
li{{margin-bottom:.8rem}}</style></head><body>
<h1>{html.escape(title)}</h1>
<p class="summary"><b>{verdict}</b> — {s["checked_claims"]} claims checked: {s["SUPPORTED"]} supported,
{s["REFUTED"]} refuted, {s["NOT ENOUGH INFO"]} not enough info. Grey text was not check-worthy.</p>
<div class="draft">{''.join(parts)}</div>
<h2>Claims and cited evidence</h2><ol style="list-style:none;padding-left:0">{''.join(notes)}</ol>
<p style="color:#666;font-size:.85em">All products and sources are fictional demo data.</p>
</body></html>"""

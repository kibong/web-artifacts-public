#!/usr/bin/env python3
"""Generate root index.html from <slug>/meta.json and audit artifact hygiene."""

from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import unquote

KST = timezone(timedelta(hours=9))

SOURCE_LABELS = {
    "claude": "Claude Artifact",
    "chatgpt-site": "ChatGPT Site",
    "web-artifacts": "Web Artifacts",
    "local": "Local HTML",
}

SKIP_DIRS = {".git", "scripts", "templates", "src-jsx", ".github", "node_modules"}


def load_site_config(root: Path) -> dict:
    site_file = root / "site.json"
    if site_file.is_file():
        return json.loads(site_file.read_text(encoding="utf-8"))
    return {
        "title": "Web Artifacts",
        "subtitle": "Technical web artifacts & experiment reports",
    }


def _dir_latest_mtime_kst(art_dir: Path) -> datetime:
    latest = 0.0
    for p in art_dir.rglob("*"):
        if p.is_file():
            mt = p.stat().st_mtime
            if mt > latest:
                latest = mt
    if latest <= 0.0:
        latest = art_dir.stat().st_mtime
    return datetime.fromtimestamp(latest, tz=KST)


def get_last_updated(root: Path, slug: str) -> tuple[str, str]:
    """Return (iso_kst, display_kst) for an artifact directory using git log (or mtime if locally dirty)."""
    art_dir = root / slug
    dt: datetime | None = None
    try:
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--", slug],
            capture_output=True,
            text=True,
            check=False,
        )
        if dirty.returncode == 0 and not dirty.stdout.strip():
            log = subprocess.run(
                ["git", "-C", str(root), "log", "-1", "--format=%cI", "--", slug],
                capture_output=True,
                text=True,
                check=False,
            )
            iso_str = log.stdout.strip()
            if log.returncode == 0 and iso_str:
                dt = datetime.fromisoformat(iso_str).astimezone(KST)
    except OSError:
        dt = None

    if dt is None:
        dt = _dir_latest_mtime_kst(art_dir)

    return dt.isoformat(timespec="seconds"), dt.strftime("%Y-%m-%d %H:%M KST")


def discover_artifacts(root: Path) -> list[dict]:
    items = []
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name in SKIP_DIRS or child.name.startswith("."):
            continue
        meta_path = child / "meta.json"
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta.setdefault("slug", child.name)
        meta.setdefault("title", child.name)
        meta.setdefault("summary", "")
        meta.setdefault("source", "local")
        meta.setdefault("category", "General")
        meta.setdefault("date", "")
        meta.setdefault("icon", "📄")
        updated_iso, updated_display = get_last_updated(root, child.name)
        meta["updated_iso"] = updated_iso
        meta["updated_display"] = updated_display
        items.append(meta)
    items.sort(key=lambda x: (x.get("updated_iso", ""), x.get("date", ""), x["slug"]), reverse=True)
    return items


def audit_artifacts(root: Path, artifacts: list[dict]) -> list[str]:
    issues: list[str] = []
    root_resolved = root.resolve()

    for meta in artifacts:
        slug = meta["slug"]
        art_dir = root / slug
        index_file = art_dir / "index.html"
        if not index_file.is_file():
            issues.append(f"[{slug}] missing index.html")
            continue

        # Check HTML, CSS, JS, MJS files inside artifact dir
        text_files = [
            p for p in art_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in {".html", ".htm", ".css", ".js", ".mjs"}
        ]
        for tf in text_files:
            rel_tf = tf.relative_to(root)
            content = tf.read_text(encoding="utf-8", errors="ignore")

            if "cdn-cgi/challenge-platform" in content:
                issues.append(f"[{rel_tf}] leftover Cloudflare challenge script")
            if "frame.claudeusercontent.com" in content:
                issues.append(f"[{rel_tf}] leftover frame.claudeusercontent.com URL")
            if "<!-- frame-runtime -->" in content or "window.__FRAME_PREAMBLE" in content:
                issues.append(f"[{rel_tf}] leftover Claude frame-runtime wrapper")

            if not meta.get("allow_chatgpt_site_links"):
                m = re.search(r"https?://[^\s\"'<>`]+\.chatgpt\.site[^\s\"'<>`]*", content)
                if m:
                    issues.append(f"[{rel_tf}] leftover .chatgpt.site URL: {m.group(0)}")

            # Root-relative paths in HTML / JS / CSS
            if tf.suffix.lower() in {".html", ".htm"}:
                for m in re.finditer(r'(?:src|href)\s*=\s*["\'](/[^/"\'][^"\']*)["\']', content):
                    issues.append(f"[{rel_tf}] root-relative attribute path: {m.group(1)}")
                for m in re.finditer(r'(?:src|href)\s*=\s*["\']([^"\']+)["\']', content):
                    ref = m.group(1).strip()
                    if not ref or ref.startswith(("#", "http://", "https://", "data:", "mailto:", "tel:", "javascript:", "//")):
                        continue
                    clean_ref = unquote(ref.split("#", 1)[0].split("?", 1)[0])
                    if not clean_ref:
                        continue
                    target = (tf.parent / clean_ref).resolve()
                    try:
                        target.relative_to(root_resolved)
                    except ValueError:
                        issues.append(f"[{rel_tf}] relative path escapes repo root: {ref}")
                        continue
                    if not target.exists():
                        issues.append(f"[{rel_tf}] broken relative asset/link: {ref}")
            elif tf.suffix.lower() == ".css":
                for m in re.finditer(r'url\(\s*["\']?([^"\')]+)["\']?\s*\)', content):
                    ref = m.group(1).strip()
                    if not ref or ref.startswith(("#", "http://", "https://", "data:", "//")):
                        continue
                    if ref.startswith("/"):
                        issues.append(f"[{rel_tf}] root-relative CSS url(): {ref}")
                        continue
                    clean_ref = unquote(ref.split("#", 1)[0].split("?", 1)[0])
                    target = (tf.parent / clean_ref).resolve()
                    if not target.exists():
                        issues.append(f"[{rel_tf}] broken CSS url(): {ref}")
            elif tf.suffix.lower() in {".js", ".mjs"}:
                for m in re.finditer(r'fetch\(\s*["\'](/[^/"\'][^"\']*)["\']', content):
                    issues.append(f"[{rel_tf}] root-relative fetch(): {m.group(1)}")
                for m in re.finditer(r'(?:fetch\(\s*|new\s+URL\(\s*)["\'](\./[^"\']+)["\']', content):
                    ref = m.group(1).strip()
                    clean_ref = unquote(ref.split("#", 1)[0].split("?", 1)[0])
                    target = (tf.parent / clean_ref).resolve()
                    if not target.exists():
                        issues.append(f"[{rel_tf}] broken JS relative fetch/URL: {ref}")

        # Validate JSON files
        for jf in art_dir.rglob("*.json"):
            try:
                json.loads(jf.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                issues.append(f"[{jf.relative_to(root)}] invalid JSON: {exc}")

    return issues


def render_index(site: dict, artifacts: list[dict]) -> str:
    title = html.escape(site.get("title", "Web Artifacts"))
    subtitle = html.escape(site.get("subtitle", ""))
    sources = sorted({a.get("source", "local") for a in artifacts})
    categories = sorted({a.get("category", "General") for a in artifacts})

    source_pills = ['<button type="button" class="pill active" data-filter-source="all">전체 출처</button>']
    for src in sources:
        label = html.escape(SOURCE_LABELS.get(src, src))
        source_pills.append(
            f'<button type="button" class="pill" data-filter-source="{html.escape(src)}">{label}</button>'
        )

    cat_options = ['<option value="all">모든 카테고리</option>']
    for cat in categories:
        cat_esc = html.escape(cat)
        cat_options.append(f'<option value="{cat_esc}">{cat_esc}</option>')

    cards_html: list[str] = []
    for item in artifacts:
        slug = html.escape(item["slug"])
        item_title = html.escape(item["title"])
        summary = html.escape(item.get("summary", ""))
        source = item.get("source", "local")
        source_label = html.escape(SOURCE_LABELS.get(source, source))
        category = html.escape(item.get("category", "General"))
        date = html.escape(item.get("date", ""))
        updated_iso = html.escape(item.get("updated_iso", ""))
        updated_display = html.escape(item.get("updated_display", ""))
        if date and updated_display and not updated_display.startswith(date):
            date_label = f"작성 {date} · 수정 {updated_display}"
        elif updated_display:
            date_label = f"수정 {updated_display}"
        else:
            date_label = date
        date_title = html.escape(
            f"작성일: {item.get('date', '-')}"
            + (f" / 최종 수정: {item.get('updated_display', '')}" if item.get("updated_display") else "")
        )
        icon = html.escape(item.get("icon", "📄"))
        search_blob = html.escape(
            f'{item["slug"]} {item["title"]} {item.get("summary", "")} {source_label} {category} {date} {item.get("updated_display", "")}'.lower()
        )
        cards_html.append(
            f'''  <article class="card" data-source="{html.escape(source)}" data-category="{category}" data-date="{date}" data-updated="{updated_iso}" data-slug="{slug}" data-search="{search_blob}">
    <div class="card-top">
      <span class="badge badge-{html.escape(source)}">{source_label}</span>
      <span class="badge badge-cat">{category}</span>
      <span class="date" title="{date_title}">{date_label}</span>
    </div>
    <a class="card-title" href="./{slug}/">{icon} {item_title}</a>
    <p class="card-summary">{summary}</p>
  </article>'''
        )

    cards_block = "\n".join(cards_html)
    pills_block = "\n      ".join(source_pills)
    cats_block = "\n        ".join(cat_options)

    return f'''<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8" />
<meta name="robots" content="noindex,nofollow" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{title}</title>
<style>
  :root {{
    --bg: #f4f6f9;
    --surface: #ffffff;
    --ink: #161b22;
    --muted: #5a6470;
    --line: #d3d9e1;
    --accent: #2563eb;
    --accent-soft: #eff6ff;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: "IBM Plex Sans KR", "Pretendard", "Apple SD Gothic Neo", "Malgun Gothic", system-ui, -apple-system, sans-serif;
    color: var(--ink);
    background: var(--bg);
    line-height: 1.55;
  }}
  .wrap {{ max-width: 900px; margin: 40px auto 72px; padding: 0 18px; }}
  header {{ margin-bottom: 22px; }}
  h1 {{ margin: 0 0 6px; font-size: 28px; letter-spacing: -0.02em; }}
  .subtitle {{ margin: 0; color: var(--muted); font-size: 14.5px; }}
  .toolbar {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    margin: 18px 0 12px;
  }}
  .search {{
    flex: 1 1 240px;
    padding: 9px 12px;
    border: 1px solid var(--line);
    border-radius: 10px;
    background: var(--surface);
    color: var(--ink);
    font: inherit;
    font-size: 14px;
  }}
  .select {{
    padding: 9px 12px;
    border: 1px solid var(--line);
    border-radius: 10px;
    background: var(--surface);
    color: var(--ink);
    font: inherit;
    font-size: 14px;
  }}
  .pills {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
  .pill {{
    border: 1px solid var(--line);
    background: var(--surface);
    color: var(--muted);
    border-radius: 999px;
    padding: 5px 12px;
    font: inherit;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
  }}
  .pill.active {{
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }}
  .count {{ font-size: 13px; color: var(--muted); margin: 0 0 14px; }}
  .list {{ display: grid; gap: 12px; }}
  .card {{
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 16px 18px;
  }}
  .card[hidden] {{ display: none; }}
  .card-top {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px 8px;
    margin-bottom: 8px;
    font-size: 12px;
  }}
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-weight: 600;
    background: #eef2f6;
    color: #334155;
  }}
  .badge-claude {{ background: #fef3c7; color: #92400e; }}
  .badge-chatgpt-site {{ background: #dcfce7; color: #166534; }}
  .badge-web-artifacts {{ background: #eff6ff; color: #1d4ed8; }}
  .badge-local {{ background: #f1f5f9; color: #475569; }}
  .badge-cat {{ background: #f8fafc; color: var(--muted); border: 1px solid var(--line); }}
  .date {{ margin-left: auto; color: var(--muted); font-variant-numeric: tabular-nums; }}
  .card-title {{
    display: inline-block;
    color: var(--accent);
    text-decoration: none;
    font-weight: 700;
    font-size: 16.5px;
  }}
  .card-title:hover {{ text-decoration: underline; }}
  .card-summary {{ margin: 6px 0 0; color: var(--muted); font-size: 14px; }}
  .empty {{
    padding: 28px;
    text-align: center;
    color: var(--muted);
    background: var(--surface);
    border: 1px dashed var(--line);
    border-radius: 12px;
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{title}</h1>
    <p class="subtitle">{subtitle}</p>
  </header>

  <div class="toolbar">
    <input id="q" class="search" type="search" placeholder="제목, 슬러그, 설명, 날짜 검색..." aria-label="아티팩트 검색" />
    <select id="cat" class="select" aria-label="카테고리 필터">
        {cats_block}
    </select>
    <select id="sort" class="select" aria-label="정렬 기준">
        <option value="updated">최신 수정순</option>
        <option value="date">작성일순</option>
    </select>
  </div>

  <div class="pills" role="group" aria-label="출처 필터">
      {pills_block}
  </div>

  <p class="count" id="count">총 {len(artifacts)}개 아티팩트</p>

  <section class="list" id="list">
{cards_block}
  </section>
  <div class="empty" id="empty" hidden>조건에 맞는 아티팩트가 없습니다.</div>
</div>

<script>
(() => {{
  const list = document.querySelector('#list');
  const cards = Array.from(document.querySelectorAll('.card'));
  const q = document.querySelector('#q');
  const cat = document.querySelector('#cat');
  const sortSel = document.querySelector('#sort');
  const pills = Array.from(document.querySelectorAll('[data-filter-source]'));
  const count = document.querySelector('#count');
  const empty = document.querySelector('#empty');
  let activeSource = 'all';

  function applySort() {{
    const mode = sortSel ? sortSel.value : 'updated';
    const sorted = cards.slice().sort((a, b) => {{
      const ka = mode === 'date'
        ? `${{a.dataset.date || ''}}|${{a.dataset.updated || ''}}|${{a.dataset.slug || ''}}`
        : `${{a.dataset.updated || ''}}|${{a.dataset.date || ''}}|${{a.dataset.slug || ''}}`;
      const kb = mode === 'date'
        ? `${{b.dataset.date || ''}}|${{b.dataset.updated || ''}}|${{b.dataset.slug || ''}}`
        : `${{b.dataset.updated || ''}}|${{b.dataset.date || ''}}|${{b.dataset.slug || ''}}`;
      return kb.localeCompare(ka);
    }});
    for (const card of sorted) list.appendChild(card);
  }}

  function applyFilters() {{
    const query = q.value.trim().toLowerCase();
    const category = cat.value;
    let visible = 0;
    for (const card of cards) {{
      const matchSource = activeSource === 'all' || card.dataset.source === activeSource;
      const matchCat = category === 'all' || card.dataset.category === category;
      const matchQuery = !query || (card.dataset.search || '').includes(query);
      const show = matchSource && matchCat && matchQuery;
      card.hidden = !show;
      if (show) visible += 1;
    }}
    count.textContent = visible === cards.length
      ? `총 ${{cards.length}}개 아티팩트`
      : `${{visible}} / ${{cards.length}}개 표시 중`;
    empty.hidden = visible > 0;
  }}

  q.addEventListener('input', applyFilters);
  cat.addEventListener('change', applyFilters);
  if (sortSel) sortSel.addEventListener('change', applySort);
  for (const pill of pills) {{
    pill.addEventListener('click', () => {{
      activeSource = pill.dataset.filterSource || 'all';
      for (const p of pills) p.classList.toggle('active', p === pill);
      applyFilters();
    }});
  }}
}})();
</script>
</body>
</html>
'''


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if audit finds issues")
    parser.add_argument("--check-only", action="store_true", help="Audit without rewriting index.html")
    args = parser.parse_args()

    root = args.root.resolve()
    site = load_site_config(root)
    artifacts = discover_artifacts(root)
    issues = audit_artifacts(root, artifacts)

    if not args.check_only:
        (root / "index.html").write_text(render_index(site, artifacts), encoding="utf-8")

    print(f"Indexed {len(artifacts)} artifacts in {root}")
    if issues:
        print(f"Audit warnings/errors ({len(issues)}):", file=sys.stderr)
        for issue in issues:
            print(f"  - {issue}", file=sys.stderr)
        if args.strict:
            return 1
    else:
        print("Audit passed: 0 issues")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

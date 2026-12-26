"""
Reads specification artifacts of any kind and indexes them by requirement ID.

  read_document(path)  -> text   .docx (paragraphs+tables in order, embedded
                                  diagrams), .xlsx (row blocks), .pdf, .md/.txt/
                                  .csv/.json/.yaml, PlantUML/Mermaid, images
  SpecIndex.build(paths)         every requirement ID found (BR-SYS-001, UC-12,
                                  AFR-3.2, REQ-104 ...) mapped to its full text;
                                  ranges like "BR-SYS-001–015" expand.

Nothing here knows any particular domain: IDs are recognised by shape.
Diagram images are transcribed by a vision model (config.VISION_MODELS) when
one is available; otherwise they are listed as unread.
"""
from __future__ import annotations

import io
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

TEXT_EXT = {".txt", ".md", ".markdown", ".puml", ".plantuml", ".pu", ".mmd", ".mermaid", ".json", ".csv",
            ".yaml", ".yml", ".uml", ".rst", ".adoc", ".feature", ".sql", ".xml", ".html", ".htm"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
DOC_EXT = {".docx", ".pdf", ".xlsx", ".xlsm", ".pptx"}
MIN_IMAGE_BYTES = 3000
MAX_IMAGES = int(os.getenv("MAX_SPEC_IMAGES", "60"))

#: A requirement id by shape: BR-SYS-012, SYS-UC-001, CW-SYS-01, AFR-SYS-003.1, UC-1, REQ-104
ID_RE = re.compile(r"\b[A-Z][A-Z0-9]{0,6}(?:-[A-Z][A-Z0-9]{0,6}){0,2}-\d{1,4}(?:\.\d{1,3})?\b")
RANGE_RE = re.compile(r"\b((?:[A-Z][A-Z0-9]{0,6}-){1,3})(\d{1,4})\s*(?:[–—-]|to|\.\.)\s*(?:\1)?(\d{1,4})\b(?!\.)")
NOT_IDS = re.compile(r"^(UTF|ISO|SHA|MD|HTTP|HTTPS|TLS|SSL|RFC|COVID|PDF|IEEE|ANSI|PEP|CVE|GPT|ES|TS)-", re.I)

VISION_PROMPT = (
    "This image comes from a software requirements document. If it shows a diagram (state machine, "
    "use case, activity, sequence, class, flowchart, swimlane, BPMN, data model, UI mock-up, or a table), "
    "transcribe it COMPLETELY and EXACTLY: as PlantUML for diagrams (every state, every transition with "
    "its full label event [guard] / action, initial and final states, every actor, lane, decision branch "
    "and condition, every class with attributes), or as a Markdown table for tables, or as a list of "
    "every field, button and label for UI mock-ups. Copy all visible text and identifiers verbatim. "
    "Do not summarise and do not invent. If the image has nothing relevant to the software (logo, "
    "photo, decoration), reply with exactly: NONE")

_images_used = 0
IMAGE_LOG: list[str] = []


def _is_id(s: str) -> bool:
    return bool(ID_RE.fullmatch(s)) and not NOT_IDS.match(s)


def find_ids(text: str) -> list[str]:
    out = []
    for m in RANGE_RE.finditer(text):
        prefix, a, b = m.group(1), m.group(2), m.group(3)
        if len(b) < len(a):
            b = a[: len(a) - len(b)] + b
        lo, hi = int(a), int(b)
        if 0 <= hi - lo <= 300:
            out += [f"{prefix}{n:0{len(a)}d}" for n in range(lo, hi + 1)]
    out += [i for i in ID_RE.findall(text) if not NOT_IDS.match(i)]
    return list(dict.fromkeys(out))


# ---------------------------------------------------------------- images
def _image_mime(data: bytes) -> str | None:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return None


def _to_png(data: bytes) -> tuple[bytes, str] | None:
    mime = _image_mime(data)
    if mime in ("image/png", "image/jpeg", "image/webp"):
        return data, mime
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        out = io.BytesIO()
        im.convert("RGB").save(out, "PNG")
        return out.getvalue(), "image/png"
    except Exception:
        return None


def transcribe_image(data: bytes, label: str) -> str:
    global _images_used
    if len(data) < MIN_IMAGE_BYTES:
        return ""
    if _images_used >= MAX_IMAGES:
        IMAGE_LOG.append(f"{label}: skipped (MAX_SPEC_IMAGES={MAX_IMAGES})")
        return f"[image {label} not read: image limit reached]"
    conv = _to_png(data)
    if not conv:
        return ""
    _images_used += 1
    import llm
    text = llm.describe_image(conv[0], conv[1], VISION_PROMPT).strip()
    if not text:
        IMAGE_LOG.append(f"{label}: no vision model could read it")
        return f"[image {label} could not be read: no vision model available]"
    IMAGE_LOG.append(f"{label}: transcribed")
    return "" if text.upper().startswith("NONE") else text


# ---------------------------------------------------------------- formats
def _read_docx(path: Path) -> str:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    d = docx.Document(str(path))
    out = []
    for child in d.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(child, d)
            text = p.text.strip()
            if not text:
                continue
            style = (p.style.name or "").lower() if p.style is not None else ""
            if style.startswith("heading") or style == "title":
                level = "".join(ch for ch in style if ch.isdigit()) or "1"
                out.append("#" * min(int(level), 6) + " " + text)
            elif "list" in style:
                out.append("- " + text)
            else:
                out.append(text)
        elif tag == "tbl":
            t = Table(child, d)
            for r, row in enumerate(t.rows):
                cells = []
                for c in row.cells:
                    v = c.text.strip().replace("\n", " ")
                    if not cells or cells[-1] != v:          # merged cells repeat
                        cells.append(v)
                out.append("| " + " | ".join(cells) + " |")
                if r == 0:
                    out.append("|" + " --- |" * len(cells))
            out.append("")
    n = 0
    for rel in d.part.rels.values():
        if "image" in rel.reltype:
            n += 1
            try:
                text = transcribe_image(rel.target_part.blob, f"{path.name} image {n}")
            except Exception as e:  # noqa: BLE001
                text = f"[embedded image not read: {e}]"
            if text:
                out.append(f"\n[Diagram {n} in {path.name}, transcribed]\n{text}")
    return "\n".join(out)


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    out = []
    for i, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        out.append(f"--- page {i} ---\n{text}")
        try:
            images = list(page.images)
        except Exception:  # noqa: BLE001
            images = []
        for j, img in enumerate(images, 1):
            t = transcribe_image(img.data, f"{path.name} p{i} image {j}")
            if t:
                out.append(f"[Diagram on page {i}, transcribed]\n{t}")
    return "\n".join(out)


def _cell(v) -> str:
    if v is None:
        return ""
    if hasattr(v, "isoformat"):
        return v.isoformat()[:10]
    return " ".join(str(v).split())


def _read_xlsx(path: Path) -> str:
    """Each sheet as blocks of `header: value` lines, one block per row."""
    import openpyxl
    wb = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
    out = []
    for ws in wb.worksheets:
        rows = [[_cell(v) for v in r] for r in ws.iter_rows(values_only=True)]
        rows = [r for r in rows if any(r)]
        if not rows:
            continue
        out.append(f"## Sheet: {ws.title}")

        def labels(r):
            return sum(1 for c in r if c and len(c) <= 60 and not re.fullmatch(r"[\d.,%\s]+", c))
        top = [(labels(r), -i, i) for i, r in enumerate(rows[:12]) if i + 1 < len(rows)]
        h = max(top)[2] if top and max(top)[0] >= 3 else None
        if h is None:
            out += ["| " + " | ".join(c for c in r if c) + " |" for r in rows]
            continue
        out += [r for r in (" ".join(c for c in row if c) for row in rows[:h]) if r]
        header = [c or f"col{j + 1}" for j, c in enumerate(rows[h])]
        data = rows[h + 1:]
        distinct = {}
        for j in range(min(12, len(header))):
            vals = [r[j] for r in data if j < len(r) and _is_id(r[j] or "")]
            if vals:
                distinct[j] = len(set(vals))
        lead = max(distinct, key=lambda j: (distinct[j], -j)) if distinct else None
        previous: list[str] = []
        for row in data:
            id_cols = [j for j, c in enumerate(row[:12]) if _is_id(c or "")]
            if lead in id_cols:
                id_cols.remove(lead)
                id_cols.insert(0, lead)
            ids = [row[j] for j in id_cols]
            title = " / ".join(dict.fromkeys(ids)) or f"row {len(out)}"
            if id_cols:
                label = next((c for c in row[id_cols[0] + 1:] if c and 3 <= len(c) <= 90 and not _is_id(c)
                              and not re.fullmatch(r"[\d.,%\s]+", c)), "")
                if label:
                    title += f" — {label}"
            lines = [f"### {title}"]
            for j, val in enumerate(row):
                if not val or j >= len(header):
                    continue
                if j < len(previous) and previous[j] == val and len(val) > 40:
                    continue
                lines.append(f"- {header[j]}: {val}")
            previous = row
            out.append("\n".join(lines))
    return "\n".join(out)


def _read_pptx(path: Path) -> str:
    try:
        from pptx import Presentation
    except ImportError:
        return "[.pptx needs: pip install python-pptx]"
    out = []
    for i, slide in enumerate(Presentation(str(path)).slides, 1):
        out.append(f"## Slide {i}")
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False) and shape.text_frame.text.strip():
                out.append(shape.text_frame.text.strip())
    return "\n".join(out)


def read_document(path: str | Path) -> str:
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".xlsx", ".xlsm"):
        return _read_xlsx(p)
    if ext == ".docx":
        return _read_docx(p)
    if ext == ".pdf":
        return _read_pdf(p)
    if ext == ".pptx":
        return _read_pptx(p)
    if ext in IMAGE_EXT:
        return transcribe_image(p.read_bytes(), p.name)
    if ext in TEXT_EXT:
        return p.read_text(encoding="utf-8", errors="replace")
    return ""


def collect(paths: list[str | Path]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            for root, dirs, names in os.walk(p):
                dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in ("node_modules", "__pycache__"))
                for n in sorted(names):
                    if n.startswith("~$"):
                        continue
                    if Path(n).suffix.lower() in TEXT_EXT | IMAGE_EXT | DOC_EXT:
                        files.append(Path(root) / n)
        elif p.is_file():
            files.append(p)
    return files


def read_all(paths: list[str | Path], log=print) -> str:
    parts = []
    for f in collect(paths):
        log(f"reading {f.name}")
        try:
            text = read_document(f).strip()
        except Exception as e:  # noqa: BLE001
            text = f"[could not read {f.name}: {type(e).__name__}: {e}]"
        if text:
            parts.append(f"===== FILE: {f.name} =====\n{text}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------- index
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
FILE_HDR_RE = re.compile(r"^===== FILE: (.*) =====$")


@dataclass
class SpecIndex:
    text: str
    sections: dict[str, list[str]] = field(default_factory=dict)
    titles: dict[str, str] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    _rank: dict[str, int] = field(default_factory=dict, repr=False)

    @classmethod
    def from_text(cls, text: str) -> "SpecIndex":
        idx = cls(text=text)
        lines = text.splitlines()
        current, i = "", 0
        while i < len(lines):
            line = lines[i]
            fm = FILE_HDR_RE.match(line)
            if fm:
                current = fm.group(1)
                i += 1
                continue
            hm = HEADING_RE.match(line)
            if hm and ID_RE.match(hm.group(2).strip()):
                level = len(hm.group(1))
                j = i + 1
                while j < len(lines):
                    nm = HEADING_RE.match(lines[j])
                    if FILE_HDR_RE.match(lines[j]) or (nm and len(nm.group(1)) <= level):
                        break
                    j += 1
                body = "\n".join(lines[i:j]).strip()
                heading = hm.group(2).strip()
                ids = [x for x in ID_RE.findall(re.split(r"\s[—–-]\s", heading)[0]) if not NOT_IDS.match(x)] \
                    or [x for x in ID_RE.findall(heading)[:1] if not NOT_IDS.match(x)]
                for k in ids:
                    idx._add(k, body, heading, current)
                i += 1                     # keep scanning inside: nested IDs and table rows count too
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 2 and _is_id(cells[0]):
                title = next((c for c in cells[1:] if c and not _is_id(c)), "")
                # a table row may continue on following rows of the same table (key | value style)
                j, body_lines = i + 1, [line.strip()]
                while j < len(lines) and lines[j].startswith("|") and not _is_id(
                        lines[j].strip().strip("|").split("|")[0].strip()) and len(body_lines) < 40:
                    if not re.fullmatch(r"\|(\s*-+\s*\|)+", lines[j].strip()):
                        body_lines.append(lines[j].strip())
                    j += 1
                idx._add(cells[0], "\n".join(body_lines), f"{cells[0]} — {title}", current, weak=len(body_lines) == 1)
                i = j
                continue
            i += 1
        return idx

    @classmethod
    def build(cls, paths, log=print) -> "SpecIndex":
        return cls.from_text(read_all(paths, log))

    def _add(self, key, body, heading, source, weak=False):
        bucket = self.sections.setdefault(key, [])
        if body not in bucket:
            if weak:
                bucket.append(body)
            else:
                bucket.insert(sum(1 for b in bucket if not b.startswith("|") or "\n" in b), body)
        rank = 0 if not heading.startswith(key) else (1 if weak or source.lower().endswith((".xlsx", ".xlsm")) else 2)
        if rank > self._rank.get(key, -1):
            self.titles[key] = heading[:180]
            self._rank[key] = rank
        self.sources.setdefault(key, source)

    def ids(self) -> list[str]:
        return sorted(self.sections)

    def kinds(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = {}
        for k in self.sections:
            groups.setdefault(re.sub(r"\d", "#", k), []).append(k)
        return {g: sorted(v) for g, v in sorted(groups.items())}

    def title(self, k: str) -> str:
        t = self.titles.get(k, k)
        return t[len(k):].lstrip(" —-:/|") if t.startswith(k) else t

    def catalog(self, max_title: int = 110) -> str:
        return "\n".join(f"{k}  {self.title(k)[:max_title]}" for g in self.kinds().values() for k in g)

    def lookup(self, refs, budget: int = 20000) -> str:
        if isinstance(refs, str):
            refs = [refs]
        wanted = find_ids(" ".join(refs))
        parts, used = [], 0
        for k in wanted:
            for body in self.sections.get(k, [])[:2]:
                if any(body in p for p in parts):
                    continue
                if used + len(body) > budget:
                    room = budget - used
                    if room > 600:
                        parts.append(body[:room] + "\n[... section clipped for space ...]")
                    parts.append(f"[... more omitted for space, starting at {k} ...]")
                    return "\n\n".join(parts)
                parts.append(body)
                used += len(body)
        return "\n\n".join(parts)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "SPEC_FULL.md").write_text(self.text, encoding="utf-8")
        (folder / "spec_index.json").write_text(json.dumps(
            {"sections": self.sections, "titles": self.titles, "sources": self.sources}, ensure_ascii=False),
            encoding="utf-8")
        (folder / "SPEC_CATALOG.txt").write_text(self.catalog(), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "SpecIndex":
        d = json.loads((folder / "spec_index.json").read_text(encoding="utf-8"))
        return cls(text=(folder / "SPEC_FULL.md").read_text(encoding="utf-8"), sections=d["sections"],
                   titles=d["titles"], sources=d["sources"])


def chunks(text: str, size: int = 28000) -> list[str]:
    """Split on file/heading boundaries into pieces of about `size` characters."""
    out, cur = [], []
    n = 0
    for block in re.split(r"(?=^===== FILE: |^#{1,3} )", text, flags=re.M):
        if n + len(block) > size and cur:
            out.append("".join(cur))
            cur, n = [], 0
        while len(block) > size:
            out.append(block[:size])
            block = block[size:]
        cur.append(block)
        n += len(block)
    if cur:
        out.append("".join(cur))
    return [c for c in out if c.strip()]

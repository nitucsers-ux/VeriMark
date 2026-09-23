"""Convert the project's Markdown documents to Word (.docx).

Why this exists rather than a bare `pandoc -o out.docx`
-------------------------------------------------------
Pandoc's docx writer emits tables with `<w:tblW w:type="pct" w:w="0.0"/>` and an
empty `<w:tblGrid/>` when the Markdown source carries no explicit column widths,
which every pipe table does. Word tolerates that and auto-fits; LibreOffice and
several Word versions render the table with collapsed columns, so the data
columns disappear. Word tables need widths declared in two places -- a
`<w:gridCol>` per column on the table and a `<w:tcW>` on every cell, both in
DXA twips -- so this script post-processes pandoc's output to supply them.

Column widths are allocated in proportion to the longest cell in each column,
with a floor, so numeric columns stay narrow and prose columns get the room.

Usage
    python scripts/md_to_docx.py README.md -o README.docx
    python scripts/md_to_docx.py *.md --outdir build/
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from typing import List

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

# US Letter (12240 twips) minus 1 inch margins each side
DEFAULT_TEXT_WIDTH = 9360
MIN_COL_FRACTION = 0.07


def build_reference(path: str, page_w: int = 12240, page_h: int = 15840,
                    margin: int = 1440, font: str = "Calibri") -> str:
    """Write a pandoc reference document with Letter page size and margins."""
    base = subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"],
                          capture_output=True, check=True).stdout
    tmp = tempfile.mkdtemp()
    raw = os.path.join(tmp, "base.docx")
    with open(raw, "wb") as fh:
        fh.write(base)
    work = os.path.join(tmp, "unpacked")
    with zipfile.ZipFile(raw) as z:
        z.extractall(work)

    styles = os.path.join(work, "word", "styles.xml")
    s = open(styles, encoding="utf-8").read()
    s = s.replace(
        '<w:rFonts w:asciiTheme="minorHAnsi" w:eastAsiaTheme="minorEastAsia" '
        'w:hAnsiTheme="minorHAnsi" w:cstheme="minorBidi"/>',
        f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:cs="{font}"/>')
    open(styles, "w", encoding="utf-8").write(s)

    doc = os.path.join(work, "word", "document.xml")
    d = open(doc, encoding="utf-8").read()
    sect = (f'<w:sectPr><w:pgSz w:w="{page_w}" w:h="{page_h}"/>'
            f'<w:pgMar w:top="{margin}" w:right="{margin}" w:bottom="{margin}" '
            f'w:left="{margin}" w:header="720" w:footer="720" w:gutter="0"/>'
            f'</w:sectPr>')
    d = (re.sub(r"<w:sectPr>.*?</w:sectPr>", sect, d, flags=re.S)
         if "<w:sectPr" in d else d.replace("</w:body>", sect + "</w:body>"))
    open(doc, "w", encoding="utf-8").write(d)

    _rezip(work, path)
    return path


def _rezip(folder: str, out_path: str) -> None:
    if os.path.exists(out_path):
        os.remove(out_path)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(folder):
            for f in files:
                full = os.path.join(root, f)
                z.write(full, os.path.relpath(full, folder))


def _cell_text(tc) -> str:
    return "".join(t.text or "" for t in tc.iter(f"{W}t"))


def fix_table_widths(docx_path: str, text_width: int = DEFAULT_TEXT_WIDTH) -> int:
    """Give every table an explicit grid and per-cell widths. Returns table count."""
    import xml.etree.ElementTree as ET

    ET.register_namespace("w", NS)
    work = tempfile.mkdtemp()
    with zipfile.ZipFile(docx_path) as z:
        z.extractall(work)

    doc = os.path.join(work, "word", "document.xml")
    tree = ET.parse(doc)
    root = tree.getroot()
    n_tables = 0

    for tbl in root.iter(f"{W}tbl"):
        rows = tbl.findall(f"{W}tr")
        if not rows:
            continue
        n_cols = max(len(r.findall(f"{W}tc")) for r in rows)
        if n_cols == 0:
            continue

        # Width demand per column, from the longest cell in that column
        demand = [1.0] * n_cols
        for r in rows:
            for i, tc in enumerate(r.findall(f"{W}tc")[:n_cols]):
                demand[i] = max(demand[i], float(len(_cell_text(tc).strip())))
        total = sum(demand) or 1.0
        fracs = [d / total for d in demand]
        # Apply a floor so a one-character column is still readable
        fracs = [max(f, MIN_COL_FRACTION) for f in fracs]
        scale = sum(fracs)
        widths = [int(text_width * f / scale) for f in fracs]
        widths[-1] += text_width - sum(widths)      # absorb rounding

        # Table properties: fixed layout at the full text width
        tblPr = tbl.find(f"{W}tblPr")
        if tblPr is None:
            tblPr = ET.SubElement(tbl, f"{W}tblPr")
            tbl.remove(tblPr)
            tbl.insert(0, tblPr)
        for tag in (f"{W}tblW", f"{W}tblLayout"):
            for old in tblPr.findall(tag):
                tblPr.remove(old)
        tblW = ET.SubElement(tblPr, f"{W}tblW")
        tblW.set(f"{W}w", str(text_width))
        tblW.set(f"{W}type", "dxa")
        layout = ET.SubElement(tblPr, f"{W}tblLayout")
        layout.set(f"{W}type", "fixed")

        # Table grid
        for old in tbl.findall(f"{W}tblGrid"):
            tbl.remove(old)
        grid = ET.Element(f"{W}tblGrid")
        for wdt in widths:
            gc = ET.SubElement(grid, f"{W}gridCol")
            gc.set(f"{W}w", str(wdt))
        tbl.insert(list(tbl).index(tblPr) + 1, grid)

        # Per-cell widths
        for r in rows:
            for i, tc in enumerate(r.findall(f"{W}tc")[:n_cols]):
                tcPr = tc.find(f"{W}tcPr")
                if tcPr is None:
                    tcPr = ET.Element(f"{W}tcPr")
                    tc.insert(0, tcPr)
                for old in tcPr.findall(f"{W}tcW"):
                    tcPr.remove(old)
                tcW = ET.Element(f"{W}tcW")
                tcW.set(f"{W}w", str(widths[i]))
                tcW.set(f"{W}type", "dxa")
                tcPr.insert(0, tcW)
        n_tables += 1

    tree.write(doc, xml_declaration=True, encoding="UTF-8")
    _rezip(work, docx_path)
    shutil.rmtree(work, ignore_errors=True)
    return n_tables


def preprocess_markdown(text: str) -> str:
    """Small fixes that matter once the text becomes a Word document."""
    # Caret exponents -> Unicode superscripts, so 2^32 does not render literally
    sup = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
    text = re.sub(r"(?<=\w)\^(-?\d+)\b", lambda m: m.group(1).translate(sup), text)
    # Keep consecutive metadata lines on separate lines in Word
    text = re.sub(r"(?m)^(\*\*(?:Manuscript|Authors|Journal|Decision)[^\n]*?)$",
                  r"\1  ", text)
    return text


def convert(md_path: str, out_path: str, reference: str) -> None:
    src = open(md_path, encoding="utf-8").read()
    tmp_md = tempfile.NamedTemporaryFile("w", suffix=".md", delete=False,
                                         encoding="utf-8")
    tmp_md.write(preprocess_markdown(src))
    tmp_md.close()
    cmd = ["pandoc", tmp_md.name, "-o", out_path,
           "--reference-doc", reference,
           "-f", "markdown+pipe_tables+backtick_code_blocks+hard_line_breaks",
           "-t", "docx", "--wrap=none"]
    subprocess.run(cmd, check=True)
    os.unlink(tmp_md.name)
    n = fix_table_widths(out_path)
    size = os.path.getsize(out_path) / 1024
    print(f"  {os.path.basename(out_path):<34} {size:6.1f} kB  "
          f"({n} table{'s' if n != 1 else ''} sized)")


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--font", default="Calibri")
    args = ap.parse_args(argv)

    if shutil.which("pandoc") is None:
        print("pandoc is required: https://pandoc.org/installing.html")
        return 1

    ref = os.path.join(tempfile.mkdtemp(), "reference.docx")
    build_reference(ref, font=args.font)

    for src in args.inputs:
        if args.output and len(args.inputs) == 1:
            dst = args.output
        else:
            base = os.path.splitext(os.path.basename(src))[0] + ".docx"
            dst = os.path.join(args.outdir or os.path.dirname(src) or ".", base)
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        convert(src, dst, ref)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

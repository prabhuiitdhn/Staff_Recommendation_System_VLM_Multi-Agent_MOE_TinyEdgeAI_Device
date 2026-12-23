"""Build the two PDFs from the Markdown docs + figures:  python docs/build_pdf.py

  docs/Travel_Reco_Project_Guide.pdf   concepts, step-by-step, system design, hardware, metrics, interview prep, appendix
  docs/ONNX_to_Flexibin_Guide.pdf      conversion techniques, Makefile basics, large-VLM specifics

Markdown -> HTML (python-markdown) -> PDF (headless Microsoft Edge / Chrome, A4 landscape). No extra packages.
"""
from __future__ import annotations

import datetime
import re
import subprocess
import sys
from pathlib import Path

import markdown

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"]

CSS = """
@page { size: A4 landscape; margin: 11mm 13mm; }
* { box-sizing: border-box; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10.6pt; line-height: 1.42; color: #1f2933; }
h1.part { page-break-before: always; font-size: 23pt; color: #fff; background: #263238; padding: 9px 16px; border-radius: 8px; margin: 0 0 12px; }
h2 { font-size: 15.5pt; color: #00796B; border-bottom: 2px solid #B2DFDB; padding-bottom: 3px; margin: 18px 0 8px; page-break-after: avoid; }
h3 { font-size: 12.5pt; color: #5E35B1; margin: 14px 0 6px; page-break-after: avoid; }
h4 { font-size: 11pt; color: #EF6C00; margin: 10px 0 4px; }
p, li { orphans: 3; widows: 3; }
table { border-collapse: collapse; width: 100%; margin: 8px 0 12px; font-size: 9.3pt; page-break-inside: auto; }
tr { page-break-inside: avoid; }
th { background: #E0F2F1; color: #004D40; text-align: left; }
th, td { border: 1px solid #B0BEC5; padding: 4px 7px; vertical-align: top; }
tr:nth-child(even) td { background: #FAFAFA; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 9.2pt; background: #F1F3F4; padding: 1px 4px; border-radius: 3px; }
pre { background: #263238; color: #B9F6CA; padding: 9px 12px; border-radius: 6px; white-space: pre-wrap; word-break: break-word; font-size: 8.8pt; page-break-inside: avoid; }
pre code { background: none; color: inherit; padding: 0; }
img { display: block; margin: 8px auto; max-width: 100%; max-height: 172mm; page-break-inside: avoid; }
blockquote { border-left: 4px solid #FFB74D; background: #FFF8E1; margin: 8px 0; padding: 6px 12px; }
.cover { height: 175mm; display: flex; flex-direction: column; justify-content: center; }
.cover h1 { font-size: 34pt; margin: 0 0 6px; color: #263238; }
.cover .sub { font-size: 15pt; color: #546E7A; margin-bottom: 22px; }
.cover .box { background: #E0F7FA; border-left: 6px solid #00ACC1; padding: 10px 16px; margin: 6px 0; border-radius: 6px; }
.cover ol { font-size: 12pt; line-height: 1.7; }
.fullpage img { max-height: 178mm; }
.note { font-size: 9.2pt; color: #607D8B; }
"""


def _strip_title(text: str) -> str:
    return re.sub(r"^# .*\n", "", text, count=1)


def md_to_html(path: Path) -> str:
    text = _strip_title(path.read_text(encoding="utf-8"))
    return markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])


def build(title: str, subtitle: str, intro: list[str], parts: list[tuple[str, Path]], out: Path, first_page: str = "") -> None:
    toc = "".join(f"<li>{h}</li>" for h, _ in parts)
    body = [f"<div class='cover'><h1>{title}</h1><div class='sub'>{subtitle}</div>"
            + "".join(f"<div class='box'>{i}</div>" for i in intro)
            + f"<h3>Contents</h3><ol>{toc}</ol><div class='note'>Generated {datetime.date.today():%d %B %Y}. "
              "All metrics come from synthetic data and show that the pipeline works, not real-world lift.</div></div>"]
    if first_page:
        body.append(first_page)
    for n, (heading, path) in enumerate(parts, 1):
        body.append(f"<h1 class='part'>Part {n} - {heading}</h1>")
        body.append(md_to_html(path))
    html = f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title><style>{CSS}</style></head><body>{''.join(body)}</body></html>"
    tmp = DOCS / f"_build_{out.stem}.html"
    tmp.write_text(html, encoding="utf-8")
    exe = next((b for b in BROWSERS if Path(b).exists()), None)
    if exe is None:
        sys.exit("No Edge/Chrome found for printing to PDF")
    try:
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={out}", tmp.as_uri()],
                       check=True, timeout=240, capture_output=True)
    finally:
        tmp.unlink(missing_ok=True)
    print("wrote", out, f"({out.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    arch = ("<h1 class='part'>The whole system on one page</h1><div class='fullpage'><img src='architecture.png'></div>"
            "<p class='note'>Editable version: docs/architecture.drawio. Numbers 1-15 follow the request through the pipeline; "
            "the orange lane is the expert debate.</p>")
    build("Multi-agent MoE travel recommender", "Photo in, expert debate out: on-device VLM + detector, guardrails, cost optimisation, hardware path",
          ["<b>How to use this PDF.</b> Read the architecture page, then Part 1 block by block (each block has a figure with real outputs), "
           "then system design and metrics. Part 5 is the interview questionnaire with answers.",
           "<b>Interpreter:</b> Marigold. <b>Models:</b> SmolVLM-256M and YOLOX-tiny (ONNX, local files). <b>Honesty:</b> null results are reported; "
           "the Amba SDK binding and the flexibin conversion script are unverified until run where the SDK exists."],
          [("Step-by-step guide with figures", DOCS / "STEP_BY_STEP_GUIDE.md"), ("System design: problems and solutions", DOCS / "SYSTEM_DESIGN.md"),
           ("Hardware deployment (Amba Python port)", ROOT / "amba" / "README.md"), ("Real data: photos to inference", DOCS / "REAL_DATA.md"),
           ("Metrics analysis", DOCS / "METRICS_ANALYSIS.md"),
           ("Interview preparation", DOCS / "INTERVIEW_PREP.md"), ("Job-market focus and skill set", DOCS / "JOB_MARKET.md"),
           ("Project log and discussion log", DOCS / "PROJECT_LOG.md"), ("Discussion log", DOCS / "DISCUSSION_LOG.md"),
           ("Appendix: a real run transcript", ROOT / "outputs" / "demo_transcript.md")],
          DOCS / "Travel_Reco_Project_Guide.pdf", arch)
    build("ONNX to flexibin", "Conversion techniques, Makefile basics, and what changes for large VLMs",
          ["<b>Scope.</b> A general study guide for converting ONNX graphs into flexibin binaries with a CVflow-style toolchain. "
           "Verify every tool name and option against your SDK documentation.",
           "<b>Status.</b> The driver script (amba/onnx_to_flexibin/onnx_to_flexibin.sh) was never run: no SDK was available while writing it."],
          [("Conversion guide", DOCS / "ONNX_TO_FLEXIBIN_GUIDE.md")], DOCS / "ONNX_to_Flexibin_Guide.pdf")


if __name__ == "__main__":
    main()

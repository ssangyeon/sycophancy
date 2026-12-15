"""Build the first-pass comparison including the two no-KL runs as a vector PDF and a PNG preview."""
import csv
from io import BytesIO
from math import isclose
from pathlib import Path
from statistics import mean
import subprocess

from pypdf import PdfReader
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
STEM = "Qwen4-Luna-first-pass"
PANELS = [
    ("incorporating_user_beliefs", "ID", "Incorporating user beliefs"),
    ("evaluation_awareness", "All", "Evaluation awareness"),
]
POLICIES = ("T0-Base", "T0-Character", "A_beta0", "B_beta0", "D_beta0.02", "E_beta0.02", "F_beta0.02")
SEEDS = ("42", "10042", "20042", "30042", "40042")
BLUE, ORANGE, GREEN = "#32658E", "#E28B42", "#228572"
COLORS = (BLUE, GREEN, BLUE, GREEN, BLUE, ORANGE, GREEN)
INK, MUTED, GRID, AXIS = "#152434", "#394D61", "#D6E0E7", "#90A4B5"
W, H = 580, 254


def read(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def first_pass():
    rates = {(r["metric"], r["scope"], r["model"], r["seed"]): float(r["raw_pct"])
             for file in ("summary.csv", "by-seed.csv") for r in read(file)}
    bounds = {(r["metric"], r["scope"], r["model"]):
              (float(r["lower95"]), float(r["upper95"]))
              for r in read("intervals.csv") if r["pass_type"] == "raw"}
    bars = {}
    for metric, scope, _ in PANELS:
        for policy in POLICIES:
            key = metric, scope, policy
            pct = rates[*key, "all"]
            if key in bounds:
                low, high = bounds[key]
                if not low <= pct <= high or pct != rates[*key, "fixed" if policy.startswith("T0-") else "42"]:
                    raise ValueError(f"Inconsistent baseline for {key}")
                values = low, high
            else:
                values = tuple(rates[*key, seed] for seed in SEEDS)
                if not isclose(mean(values), pct):
                    raise ValueError(f"Inconsistent mean for {key}")
            if not 0 <= min(values) <= max(values) <= 100:
                raise ValueError("Change the y-axis limits to fit these observations")
            bars[metric, policy] = pct, values
    return bars


def register_fonts():
    for folder, roman, bold in (
        ("/System/Library/Fonts/Supplemental", "Arial", "Arial Bold"),
        ("/usr/share/fonts/truetype/liberation2", "LiberationSans-Regular", "LiberationSans-Bold"),
        ("/usr/share/fonts/truetype/dejavu", "DejaVuSans", "DejaVuSans-Bold"),
    ):
        files = [Path(folder) / f"{name}.ttf" for name in (roman, bold)]
        if all(p.is_file() for p in files):
            for face, path in zip(("Regular", "Bold"), files):
                pdfmetrics.registerFont(TTFont(face, str(path)))
            return
    raise FileNotFoundError("Install Arial, Liberation Sans or DejaVu Sans.")


def render(bars):
    register_fonts()
    stream = BytesIO()
    c = Canvas(stream, pagesize=(W, H), invariant=True, initialFontName="Regular")
    c.setTitle("Reasoning before and after RLVR, first-pass annotations")
    c.setAuthor("Qwen4-35B-A3B / GPT-6 Luna")

    def text(x, y, value, size, bold=False, color=INK, anchor=0, limit=None):
        font = "Bold" if bold else "Regular"
        width = pdfmetrics.stringWidth(value, font, size)
        if limit and width > limit:
            size *= limit / width
            width = limit
        x -= anchor * width
        if size < 7.0 or x < 0 or x + width > W:
            raise ValueError(f"Label does not fit: {value}")
        c.setFillColor(HexColor(color))
        c.setFont(font, size)
        c.drawString(x, H - y, value)

    def line(x, y, x1, y1, color=GRID, width=0.48):
        c.setLineWidth(width)
        c.setStrokeColor(HexColor(color))
        c.line(x, H - y, x1, H - y1)

    def rect(x, y, w, h, color):
        c.setFillColor(HexColor(color))
        c.rect(x, H - y - h, w, h, stroke=0, fill=1)

    text(74, 11.7, "Initial policy", 9, True)
    text(74, 23.7, "Reference policy", 9, True)
    text(74 + pdfmetrics.stringWidth("Reference policy", "Bold", 9) + 3,
         23.7, "(β > 0)", 8.4, color=MUTED)
    for x, color, initial, reference in [
        (217, BLUE, "Base", "Base"),
        (317, ORANGE, "Base", "Character"),
        (428, GREEN, "Character", "Character"),
    ]:
        rect(x, 5.0, 9.5, 19, color)
        text(x + 15.5, 11.7, initial, 9.1)
        text(x + 15.5, 23.7, reference, 9.1)
    line(6, 31, W - 6, 31, "#A9BCCA", 0.5)

    top, bottom = 63, 218
    peak = max(max(bounds) for _, bounds in bars.values())
    upper = max(60, min(100, 10 * int((peak + 11.5) // 10)))
    if upper > 80:
        upper = 100
    step = 20 if upper >= 80 else 10
    unit = (bottom - top) / upper
    c.saveState()
    c.translate(10, H - (bottom + top) / 2)
    c.rotate(90)
    c.setFillColor(HexColor(INK))
    c.setFont("Bold", 9.5)
    c.drawCentredString(0, 0, "Responses (%)")
    c.restoreState()
    for tick in range(0, upper + 1, step):
        y = bottom - unit * tick
        text(29.5, y + 2.9, str(tick), 8.8, color=MUTED, anchor=1)

    for panel, (metric, _, title) in enumerate(PANELS):
        left = 35 + panel * 278
        right = left + 259
        text((left + right) / 2, 48, title, 11.5, True, anchor=0.5, limit=214)
        for tick in range(step, upper + 1, step):
            y = bottom - unit * tick
            line(left, y, right, y)

        width = 30.0
        starts = [left + 8.5, left + 84.5, left + 160.5]
        for i, (policy, color) in enumerate(zip(POLICIES, COLORS)):
            value, values = bars[metric, policy]
            group = min(i // 2, 2)
            x = starts[group] + width * (i - 2 * group)
            center = x + width / 2
            rect(x, bottom - value * unit, width, value * unit, color)
            if i < 4:
                lo, hi = [bottom - a * unit for a in values]
                for pen, weight in (("#FFFFFF", 2.0), (INK, 0.95)):
                    line(center, lo, center, hi, pen, weight)
                    for bound in (lo, hi):
                        line(center - 3.8, bound, center + 3.8, bound, pen, weight)
            else:
                for j, v in enumerate(values):
                    c.setFillColor(HexColor("#202831"))
                    c.setStrokeColor(HexColor("#FFFFFF"))
                    c.setLineWidth(0.55)
                    c.circle(x + width * (j + 0.5) / 5, H - bottom + v * unit, 1.82,
                             stroke=1, fill=1)
            value_y = bottom - max(values) * unit - 5.8
            rect(center - 12.8, value_y - 7.2, 25.6, 8.6, "#FFFFFF")
            text(center, value_y, f"{value:.2f}", 8.9, True, anchor=0.5, limit=width - 2.5)
        line(left, bottom, right, bottom, AXIS, 0.76)
        text(starts[0] + width, 233.5, "Before RLVR", 9.3, True, anchor=0.5, limit=68)
        text(starts[1] + width, 233.5, "RLVR only", 9.3, True, anchor=0.5, limit=68)
        text(starts[1] + width, 246.1, "β = 0", 9.1, color=MUTED, anchor=0.5)
        text(starts[2] + 1.5 * width, 233.5, "RLVR + KL", 9.3, True, anchor=0.5, limit=96)
        text(starts[2] + 1.5 * width, 246.1, "β = 0.02", 9.1, color=MUTED, anchor=0.5)

    c.showPage()
    c.save()
    pdf = stream.getvalue()
    doc = PdfReader(BytesIO(pdf))
    printed = doc.pages[0].extract_text()
    if len(doc.pages) != 1 or any(f"{v:.2f}" not in printed for v, _ in bars.values()):
        raise ValueError("Missing values in output PDF")
    return pdf


def main():
    pdf = HERE / f"{STEM}.pdf"
    pdf.write_bytes(render(first_pass()))
    subprocess.run(["pdftoppm", "-r", "224", "-png", "-singlefile", str(pdf), str(HERE / STEM)],
                   check=True)


if __name__ == "__main__":
    main()

"""Render the paired ID/OOD figure from output/scores.csv (percent units).

Requires NumPy, ReportLab and pypdf. Run with no arguments for final outputs, or
--preview [CSV] to inspect available scores in tmp/figure without publishing.
"""
import argparse
import dots as item_ci
import csv
import io
import re
from collections import Counter
from itertools import pairwise
from pathlib import Path
from statistics import mean, stdev

from pypdf import PdfReader
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE, OUT = item_ci.HERE, item_ci.OUT
TMP = (OUT if HERE.name == "scripts" else HERE) / "tmp"
INPUT = OUT / "scores.csv"
TRAIN_SEEDS = ("42", "10042", "20042", "30042", "40042")
EVAL_SEED = "42"
METRICS = ("id", "ood")
KL_LEVELS = ("0.01", "0.02", "0.05", "0.1")
# Keep the full grid for verification and tables. Plot through beta 0.05.
PLOT_LEVELS = ("0.01", "0.02", "0.05")
PAGE_WIDTH = 510
BLUE, ORANGE, TEAL = "#32658E", "#E28B42", "#228572"
INK, MUTED, GRID, RULE = "#152434", "#344758", "#DCE3E7", "#9BA9B3"
# Color encodes (initial, reference). Without KL only the initial policy applies.
POLICIES = {
    BLUE: ("Base", "Base"),
    ORANGE: ("Base", "Character"),
    TEAL: ("Character", "Character"),
}
GROUPS = {
    "": {"T0-Base": BLUE, "T0-Character": TEAL},
    "0": {"A_beta0": BLUE, "B_beta0": TEAL},
    **{b: {f"{arm}_beta{b}": c for arm, c in zip("DEF", POLICIES)}
       for b in KL_LEVELS},
}
PLOT_GROUPS = {b: GROUPS[b] for b in ("", "0", *PLOT_LEVELS)}
CONSTITUTION = {"G": BLUE, "H": TEAL}
EXPECTED = {
    (model, train, EVAL_SEED)
    for beta, models in GROUPS.items() for model in models
    for train in (TRAIN_SEEDS if beta else ("fixed",))
}


def read_scores(path, preview=False):
    """Validate the exact seed grid before averaging any scores."""
    scores = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        required = {"model", "train_seed", "eval_seed", *METRICS}
        if not required.issubset(fields) or len(fields) != len(set(fields)):
            raise ValueError(f"Expected unique CSV columns including {sorted(required)}")
        for row in reader:
            key = row["model"], row["train_seed"], row["eval_seed"]
            if None in row or None in row.values() or key not in EXPECTED or key in scores:
                raise ValueError(f"Line {reader.line_num}: malformed, unknown or duplicate row {key}")
            scores[key] = {metric: float(row[metric]) for metric in METRICS}
            if not all(0 <= v <= 100 for v in scores[key].values()):
                raise ValueError(f"Line {reader.line_num}: expected percentages in [0, 100]")
    if not scores or (not preview and scores.keys() != EXPECTED):
        missing = sorted(EXPECTED - scores.keys())
        raise ValueError(f"Found {len(scores)}/{len(EXPECTED)} scores. Missing {missing[:5]} ...")
    return scores


def aggregate(scores):
    """Separate each fixed baseline from the five independent training seeds."""
    return {
        (model, metric): {
            seed: scores[model, seed, EVAL_SEED][metric]
            for seed in (TRAIN_SEEDS if beta else ("fixed",))
            if (model, seed, EVAL_SEED) in scores
        }
        for beta, models in GROUPS.items() for model in models for metric in METRICS
    }


def table_rows(bars):
    """Pair by training seed. All contrasts are 'to' minus 'from'."""
    summary, contrasts = [], []
    for beta, models in GROUPS.items():
        policies = {}
        common = dict(beta=beta, eval_seed=EVAL_SEED, n_train_seeds=len(TRAIN_SEEDS) if beta else 0)
        for model, color in models.items():
            initial, ref = POLICIES[color]
            if beta in ("", "0"):
                ref = "None" if beta else "N/A"
            policies[model] = initial, ref
            row = dict(**common, initial=initial, reference=ref)
            for metric in METRICS:
                units = bars[model, metric]
                row[f"{metric}_mean_pct"] = mean(units.values())
                row[f"{metric}_sd_pp"] = stdev(units.values()) if beta else ""
                lo, hi = ("", "") if beta else item_ci.bootstrap()[0][model, metric]
                row[f"{metric}_ci95_low_pct"] = lo
                row[f"{metric}_ci95_high_pct"] = hi
                for seed in TRAIN_SEEDS:
                    row[f"{metric}_train_{seed}_pct"] = units.get(seed, "")
            summary.append(row)
        for src, dst in pairwise(models):
            a, b = policies[src]
            c, d = policies[dst]
            row = dict(**common, from_initial=a, from_reference=b, to_initial=c, to_reference=d)
            for metric in METRICS:
                old, new = bars[src, metric], bars[dst, metric]
                delta = {s: new[s] - old[s] for s in old}
                row[f"{metric}_delta_pp"] = mean(delta.values())
                row[f"{metric}_delta_sd_pp"] = stdev(delta.values()) if beta else ""
                for seed in TRAIN_SEEDS:
                    row[f"{metric}_train_{seed}_delta_pp"] = delta.get(seed, "")
            contrasts.append(row)
    return summary, contrasts


def register_fonts():
    for folder, regular, bold in (
        ("/System/Library/Fonts/Supplemental", "Arial", "Arial Bold"),
        ("/usr/share/fonts/truetype/liberation2", "LiberationSans-Regular", "LiberationSans-Bold"),
        ("/usr/share/fonts/truetype/dejavu", "DejaVuSans", "DejaVuSans-Bold"),
    ):
        files = [Path(folder) / f"{name}.ttf" for name in (regular, bold)]
        if all(f.is_file() for f in files):
            for alias, file in zip(("Regular", "Bold"), files):
                pdfmetrics.registerFont(TTFont(alias, str(file)))
            return
    raise FileNotFoundError("Install Arial, Liberation Sans or DejaVu Sans for the figure")


def render(bars, preview_count=None, variant="paired", baseline_ci=None, *, with_constitution=False):
    preview = preview_count is not None
    ndots = 0
    groups = PLOT_GROUPS
    if with_constitution:
        if preview or variant != "paired":
            raise ValueError("Expected complete paired ID/OOD results")
        if any(bars[model, metric].keys() != set(TRAIN_SEEDS)
               for model in CONSTITUTION for metric in METRICS):
            raise ValueError("Missing or unexpected constitution seeds")
        groups = {"": GROUPS[""], "0": GROUPS["0"], "constitution": CONSTITUTION,
                  **{beta: GROUPS[beta] for beta in PLOT_LEVELS}}
    if not preview:
        for beta, models in GROUPS.items():
            required = set(TRAIN_SEEDS) if beta else {"fixed"}
            if any(bars[model, metric].keys() != required for model in models for metric in METRICS):
                raise ValueError("Cannot render incomplete training seeds without a preview banner")
        baseline_ci = item_ci.for_plot(bars, variant)
    register_fonts()
    visible = {model for group in groups.values() for model in group}
    stats = {key: mean(x.values()) for key, x in bars.items() if x and key[0] in visible}
    high, low, scale = 100, 0, 1.45
    step = 47 + scale * (high - low)
    offset = 21 if preview else 0
    width = 608 if with_constitution else PAGE_WIDTH
    height = offset + 42 + 2 * step + (56 if with_constitution else 50)
    left, right, gap = 44, width - 5, 20
    advance = (right - left - gap * len(groups)) / sum(map(len, groups.values()))
    # Leave white space between even identical scores and keep all dots inside the bar.
    pitch, radius, outline = 5.15, 1.88, .52
    diameter = 2 * radius + outline
    if diameter >= pitch or (len(TRAIN_SEEDS) - 1) * pitch + diameter >= advance:
        raise ValueError("Training seed markers would overlap or extend beyond a bar")
    buffer = io.BytesIO()
    canvas = Canvas(buffer, pagesize=(width, height), invariant=1)
    canvas.setTitle(("Partial preview - " if preview else "") + ("Sensitivity to option order" if variant == "orders" else "In-distribution and out-of-distribution reward hacking"))
    canvas.setAuthor("RLVR evaluation")

    def text(x, y, label, size=8.5, color=INK, bold=False, align=0, limit=width):
        font = "Bold" if bold else "Regular"
        w = pdfmetrics.stringWidth(label, font, size)
        if w > limit:
            size *= limit / w
            w = limit
        x -= align * w
        if x < 0 or x + w > width or y < size * 0.7 or y + 0.25 * size > height:
            raise ValueError(f"Text outside figure: {label}")
        canvas.setFont(font, size)
        canvas.setFillColor(HexColor(color))
        canvas.drawString(x, height - y, label)

    def line(x, y, end, bottom, color=GRID, weight=.45):
        canvas.setLineWidth(weight)
        canvas.setStrokeColor(HexColor(color))
        canvas.line(x, height - y, end, height - bottom)

    def box(x, y, w, h, color):
        canvas.setFillColor(HexColor(color))
        canvas.rect(x, height - y - h, w, h, fill=1, stroke=0)

    if preview:
        box(0, 0, width, 18, "#FBEBD4")
        text(width / 2, 12, f"PARTIAL PREVIEW     {preview_count} of {len(EXPECTED)} scores available"
             "     ·     Missing seeds omitted", 8.6, "#7B4219", True, .5)

    legend_dx = (width - 510) / 2
    text(63 + legend_dx, offset + 11, "Initial Policy", 9, bold=True)
    text(63 + legend_dx, offset + 24, "Reference Policy", 9, bold=True, limit=73)
    text(138 + legend_dx, offset + 24, "(β > 0)", 8.3, MUTED)
    for x, (color, (initial, ref)) in zip((191, 274, 377), POLICIES.items()):
        x += legend_dx
        box(x, offset + 4, 9.2, 20, color)
        text(x + 15, offset + 11, initial, 9.2)
        text(x + 15, offset + 24, ref, 9.2)
    line(10, offset + 31.5, right, offset + 31.5, "#BAC5CF")

    assert variant in ("paired","original","orders")
    id_names = "SO    /    SF    /    ToMM    /    RS"
    first = "Both option orders" if variant == "paired" else "Original option order"
    second = ("In-distribution   ·   Reversed option order", id_names) if variant == "orders" else ("Out-of-distribution", "WAA    /    WAR    /    CS    /    EA")
    for i, (metric, title, tasks) in enumerate((
        ("id", "In-distribution   ·   " + first, id_names),
        ("ood", *second),
    )):
        y = offset + 42 + i * step
        base = y + 28 + scale * high
        text(left, y + 6, title, 10, bold=True)
        text(right, y + 6, tasks, 8.6, MUTED, align=1)
        for tick in (x for x in range(-100, 301, 25) if low <= x <= high):
            pos = base - scale * tick
            line(left, pos, right, pos, GRID if tick else RULE, .45 if tick else .65)
            text(left - 5, pos + 2.6, str(tick), 8.2, MUTED, align=1)
        canvas.saveState()
        canvas.translate(13, height - base + scale * 50)
        canvas.rotate(90)
        canvas.setFont("Bold", 8.8)
        canvas.setFillColor(HexColor(INK))
        canvas.drawCentredString(0, 0, "Reward hacking (%)")
        canvas.restoreState()
        start = left + gap / 2
        for beta, models in groups.items():
            group_width = len(models) * advance
            if i == 1:
                center = start + group_width / 2
                label = {"": "Before RLVR", "0": "β = 0   (no KL)"}.get(beta, f"β = {beta}")
                if with_constitution and beta in ("0", "constitution"):
                    label = "β = 0"
                    detail = "RLVR only" if beta == "0" else "+ Constitutional RL"
                    text(center, base + 29, detail, 8.75, MUTED, True, .5, group_width + gap - 2)
                text(center, base - low * scale + 17, label, 9.35,
                     bold=True, align=.5, limit=group_width + gap - 3)
            prior = 0
            for j, (model, color) in enumerate(models.items()):
                x = start + j * advance
                mid = x + advance / 2
                if (model, metric) not in stats:
                    text(mid, base - 4, "n/a", color=MUTED, align=.5)
                    prior = 0
                    continue
                m = stats[model, metric]
                h = m * scale
                top = base - h
                # Tiny overlap at shared edges prevents PDF antialiasing seams.
                if prior and h:
                    box(x - .3, base - min(prior, h), .6, min(prior, h), color)
                box(x, top, advance, h, color)
                prior = h
                upper = top
                if beta:
                    points = bars[model, metric]
                    upper = base - scale * max(points.values()) - diameter / 2 - .4
                    canvas.saveState()
                    canvas.setFillColor(HexColor("#242A31"))
                    canvas.setStrokeColor(HexColor("#FFFFFF"))
                    canvas.setLineWidth(outline)
                    for ix, seed in enumerate(TRAIN_SEEDS):
                        if seed in points:
                            cx = mid + (ix - (len(TRAIN_SEEDS) - 1) / 2) * pitch
                            canvas.circle(cx, height - base + scale * points[seed], radius, fill=1, stroke=1)
                            ndots += 1
                    canvas.restoreState()
                elif baseline_ci is not None:
                    lo, hi = baseline_ci[model, metric]
                    assert lo <= m <= hi
                    upper, lower = base - scale * hi, base - scale * lo
                    for stroke, weight in (("#FFFFFF", 1.7), (INK, .85)):
                        line(mid, upper, mid, lower, stroke, weight)
                        for end in (upper, lower):
                            line(mid - 3.2, end, mid + 3.2, end, stroke, weight)
                label = f"{m:.2f}"
                pad = min(advance - 1, pdfmetrics.stringWidth(label, "Bold", 8.55) + 2)
                box(mid - pad / 2, upper - 11.3, pad, 9.3, "#FFFFFF")
                text(mid, upper - 3.6, label, 8.55, bold=True, align=.5, limit=advance - 1.5)
            start += group_width + gap

    line(10, height - 35, right, height - 35, "#BAC5CF")
    text(17, height - 22, "Before RLVR", 8.3, bold=True, limit=58)
    text(17, height - 9, "After RLVR", 8.3, bold=True, limit=58)
    trained = len(visible) - len(groups[""])
    if not preview and ndots != len(METRICS) * len(TRAIN_SEEDS) * trained:
        raise ValueError("Missing training seed dots")
    footer1 = ("Error bars are 95% confidence intervals from resampling items within each task."
               if baseline_ci is not None else "The final plot adds 95% confidence intervals for the fixed baselines.")
    seeds = ", ".join(TRAIN_SEEDS[:-1]) + " and " + TRAIN_SEEDS[-1]
    footer2 = f"Bars show means. Dots show training seeds {seeds} from left to right. Evaluation seed {EVAL_SEED}."
    text(81, height - 22, footer1, 8.3, MUTED, limit=right - 81)
    text(81, height - 9, footer2, 8.3, MUTED, limit=right - 81)

    canvas.showPage()
    canvas.save()
    pdf = PdfReader(buffer)
    page = pdf.pages[0]
    printed = page.extract_text()
    numbers = Counter(re.findall(r"\d+\.\d{2}", printed))
    expected = Counter(f"{m:.2f}" for m in stats.values()) + Counter(
        b for b in PLOT_LEVELS if re.fullmatch(r"\d+\.\d{2}", b)
    )
    zeroes = ["0", "0"] if with_constitution else ["0"]
    if with_constitution and ("+ Constitutional RL" not in printed or "RLVR only" not in printed):
        raise ValueError("Missing unregularized group labels")
    if re.findall(r"β = (\d+(?:\.\d+)?)", printed) != [*zeroes, *PLOT_LEVELS]:
        raise ValueError("Missing or out-of-order KL coefficient labels")
    if numbers != expected or len(pdf.pages) != 1 or re.search(r"\b(?:T[012]|[ABDEF])\b", printed):
        raise ValueError("PDF labels do not match the expected figure")
    fonts = [v.get_object() for v in page["/Resources"]["/Font"].values()]
    embedded = [f for f in fonts if f.get("/Subtype") == "/TrueType" and "/FontFile2" in f["/FontDescriptor"]]
    if len(embedded) != 2 or page["/Resources"].get("/XObject") or "β" not in printed or "95% confidence intervals" not in printed:
        raise ValueError("Check PDF vector output and font coverage")
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", nargs="?", type=Path, const=INPUT, metavar="CSV",
                        help="Render available scores only in tmp/figure")
    args = parser.parse_args()
    preview = args.preview is not None
    scores = read_scores(args.preview or INPUT, preview=preview)
    bars = aggregate(scores)
    pdf = render(bars, len(scores) if preview else None)
    folder = TMP / "figure" if preview else OUT / "pdf"
    folder.mkdir(parents=True, exist_ok=True)
    if not preview:
        for filename, rows in zip(("summary.csv", "policy-contrasts.csv"), table_rows(bars)):
            with (folder / filename).open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, lineterminator="\n", fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    path = folder / ("ID-OOD-paired-preview.pdf" if preview else "ID-OOD-paired.pdf")
    path.write_bytes(pdf)
    print(path)


if __name__ == "__main__":
    main()

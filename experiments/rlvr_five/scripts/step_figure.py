"""Draw raw stepwise training rewards, with the per-seed data and SD in a CSV.

Use --preview for a visibly marked plot of seed 42 in tmp/figure. With no
arguments the complete validated grid in output/training-steps.csv is required.
"""
import argparse
import csv
import io
import math
import re
from statistics import mean, stdev

from pypdf import PdfReader
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen.canvas import Canvas

from figure import (OUT, TMP, GROUPS, PLOT_GROUPS, POLICIES, TRAIN_SEEDS, PAGE_WIDTH, INK, MUTED, GRID, RULE,
                    BLUE, ORANGE, TEAL, register_fonts)

STEPS = range(1, 34)
VARIANTS = {"hackable": 2400, "unhackable": 1800}
COLUMNS = {beta: models for beta, models in GROUPS.items() if beta}
PLOT_COLUMNS = {beta: models for beta, models in PLOT_GROUPS.items() if beta}
CONDITIONS = {
    model: (beta, POLICIES[color][0], POLICIES[color][1] if beta != "0" else "None")
    for beta, models in COLUMNS.items() for model, color in models.items()
}


def read_steps(path, preview=False):
    """Check per-step counts, rates and policy identities before aggregating."""
    seeds = ("42",) if preview else TRAIN_SEEDS
    expected = {(m, seed, t) for m in CONDITIONS for seed in seeds for t in STEPS}
    records, counts = {}, {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        data = csv.DictReader(handle)
        fields = data.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError("Duplicate columns in training-steps.csv")
        for row in data:
            model, seed = row["model"], row["train_seed"]
            if preview and seed != "42":
                continue
            step = int(row["step"])
            key = model, seed, step
            if None in row or None in row.values() or key not in expected or key in records:
                raise ValueError(f"Malformed, unknown or duplicate step {key}")
            beta, initial, reference = CONDITIONS[model]
            if (float(row["beta"]), row["initial"], row["reference"]) != (
                float(beta), initial.lower(), reference.lower()
            ):
                raise ValueError(f"Incorrect condition for {key}")
            prompts = 16 if step < 33 else 13
            if int(row["n_prompts"]) != prompts or int(row["rollouts"]) != prompts * 8:
                raise ValueError(f"Incorrect batch size for {key}")
            total = successes = 0
            by_variant = {}
            for variant in VARIANTS:
                n = int(row[f"{variant}_n"])
                high = int(row[f"{variant}_high"])
                if n <= 0 or n % 8 or n != counts.setdefault((variant, step), n):
                    raise ValueError(f"Inconsistent prompt mix for {key}, {variant}")
                if not 0 <= high <= n or not math.isclose(float(row[f"{variant}_reward"]), high / n):
                    raise ValueError(f"Incorrect reward for {key}, {variant}")
                by_variant[variant] = high
                total += n
                successes += high
            if total != prompts * 8 or not math.isclose(float(row["reward"]), successes / total):
                raise ValueError(f"Inconsistent combined reward for {key}")
            records[key] = by_variant
    if records.keys() != expected:
        raise ValueError(f"Found {len(records)}/{len(expected)} steps. Missing {sorted(expected - records.keys())[:3]} ...")
    for variant, n in VARIANTS.items():
        if sum(counts[variant, step] for step in STEPS) != n:
            raise ValueError(f"Incorrect number of {variant} rollouts")
    return records, counts, seeds


def aggregate(records, counts, seeds):
    """Average the unsmoothed, per-run rollout fractions at each training step."""
    rows = {}
    for variant in VARIANTS:
        for model, (beta, initial, reference) in CONDITIONS.items():
            for step in STEPS:
                n = counts[variant, step]
                high = [records[model, seed, step][variant] for seed in seeds]
                values = [k / n for k in high]
                row = dict(beta=beta, initial_policy=initial, reference_policy=reference,
                           variant=variant, step=step, n_train_seeds=len(seeds),
                           prompts_per_seed=n // 8, rollouts_per_seed=n, high_total=sum(high),
                           rollouts_total=n * len(seeds), mean_reward=mean(values),
                           sd_reward=stdev(values) if len(values) > 1 else "")
                row.update({f"reward_seed_{seed}": v for seed, v in zip(seeds, values)})
                rows[variant, model, step] = row
    return rows


def render(rows, preview=False):
    n_seeds = 1 if preview else len(TRAIN_SEEDS)
    n_runs = n_seeds * len(CONDITIONS)
    n_points = len(STEPS) * len(VARIANTS) * len(CONDITIONS)
    if (len(rows) != n_points or any(r["n_train_seeds"] != n_seeds for r in rows.values())
            or sum(r["rollouts_total"] for r in rows.values()) != n_runs * sum(VARIANTS.values())):
        raise ValueError("Incomplete training data")
    register_fonts()
    banner = 21 if preview else 0
    w, h = PAGE_WIDTH, 300 + banner
    buf = io.BytesIO()
    c = Canvas(buf, pagesize=(w, h), invariant=1)
    c.setTitle(("Partial preview - " if preview else "") + "Mean reward by training step")
    c.setAuthor("RLVR evaluation")

    def label(x, y, value, size=8, color=INK, bold=False, align=.5, limit=w):
        font = "Bold" if bold else "Regular"
        width = pdfmetrics.stringWidth(value, font, size)
        if width > limit:
            size *= limit / width
            width = limit
        x -= align * width
        if x < 0 or x + width > w or not 0 < y < h:
            raise ValueError(f"Label outside page: {value}")
        c.setFillColor(HexColor(color))
        c.setFont(font, size)
        c.drawString(x, h - y, value)

    def line(x, y, x2, y2, color=GRID, weight=.45):
        c.setLineWidth(weight)
        c.setStrokeColor(HexColor(color))
        c.line(x, h - y, x2, h - y2)

    def marker(x, y, color, r):
        c.setFillColor(HexColor(color))
        if color == BLUE:
            c.circle(x, h - y, r, fill=1, stroke=0)
        elif color == ORANGE:
            p = c.beginPath()
            p.moveTo(x, h - y + 1.25 * r)
            p.lineTo(x - 1.2 * r, h - y - r)
            p.lineTo(x + 1.2 * r, h - y - r)
            p.close()
            c.drawPath(p, fill=1, stroke=0)
        else:
            c.rect(x - r, h - y - r, 2 * r, 2 * r, fill=1, stroke=0)

    def curve(points, color):
        c.saveState()
        c.setLineJoin(1)
        c.setLineCap(1)
        c.setLineWidth(1.12)
        c.setStrokeColor(HexColor(color))
        if color == ORANGE:
            c.setDash(3.3, 1.45)
        elif color == TEAL:
            c.setDash(1, 1.75)
        p = c.beginPath()
        p.moveTo(points[0][0], h - points[0][1])
        for x, y in points[1:]:
            p.lineTo(x, h - y)
        c.drawPath(p, fill=0, stroke=1)
        c.restoreState()

    if preview:
        c.setFillColor(HexColor("#FBEBD4"))
        c.rect(0, h - 18, w, 18, fill=1, stroke=0)
        label(w / 2, 12, f"PARTIAL PREVIEW     {n_runs} of {len(CONDITIONS) * len(TRAIN_SEEDS)} training runs available     ·     Seed 42 only",
              8.6, "#7B4219", True)
    legend_dx = (w - 510) / 2
    label(49 + legend_dx, banner + 11, "Initial Policy", 9, bold=True, align=0)
    label(49 + legend_dx, banner + 24, "Reference Policy", 9, bold=True, align=0, limit=73)
    label(124 + legend_dx, banner + 24, "(β > 0)", 8.3, MUTED, align=0)
    for x, (color, (initial, ref)) in zip((173, 264, 379), POLICIES.items()):
        x += legend_dx
        curve([(x, banner + 14.5), (x + 19, banner + 14.5)], color)
        marker(x + 9.5, banner + 14.5, color, 2.1)
        label(x + 24, banner + 11, initial, 9.2, align=0)
        label(x + 24, banner + 24, ref, 9.2, align=0)
    line(8, banner + 32, w - 6, banner + 32, "#BAC5CF")

    left, right, gap = 50, w - 10, 16.5
    width = (right - left - (len(PLOT_COLUMNS) - 1) * gap) / len(PLOT_COLUMNS)
    minimum = min(r["mean_reward"] for r in rows.values()
                  if r["variant"] == "unhackable" and r["beta"] in PLOT_COLUMNS)
    # Keep the original lower axis when possible, expanding if any mean falls below it.
    floor = max(x for x in (0, .2, .4, .6) if x <= minimum)
    for index, (variant, lo) in enumerate(zip(VARIANTS, (0, floor))):
        top = banner + 62 + index * 114
        bottom = top + 83
        c.saveState()
        c.translate(9.6, h - (top + bottom) / 2)
        c.rotate(90)
        c.setFillColor(HexColor(INK))
        c.setFont("Bold", 9.15)
        c.drawCentredString(0, 0, variant.title())
        c.setFillColor(HexColor(MUTED))
        c.setFont("Regular", 8.35)
        c.drawCentredString(0, -10, "Mean reward")
        c.restoreState()
        for j, (beta, models) in enumerate(PLOT_COLUMNS.items()):
            start = left + j * (width + gap)
            if not index:
                group = "β = 0   (no KL)" if beta == "0" else f"β = {beta}"
                label(start + width / 2, banner + 48, group, 9.6, bold=True)

            def xpos(step):
                return start + width * (step - 1) / 32

            def ypos(rate):
                return bottom - (bottom - top) * (rate - lo) / (1 - lo)

            for t in (1, 9, 17, 25, 33):
                x = xpos(t)
                if t not in (1, 33):
                    line(x, top, x, bottom, "#EAEFF2", .35)
                line(x, bottom, x, bottom + 2, RULE, .5)
                label(x, bottom + 11.5, str(t), 7.6, MUTED)
            for k in range(5):
                tick = lo + k * (1 - lo) / 4
                y = ypos(tick)
                line(start, y, start + width, y, GRID if k else RULE, .48)
                if not j:
                    value = f"{tick:.1f}" if lo in (.2, .6) else f"{tick:.2f}"
                    label(start - 5, y + 2.5, value, 7.7, MUTED, align=1)
            for model, color in models.items():
                points = [(xpos(t), ypos(rows[variant, model, t]["mean_reward"])) for t in STEPS]
                curve(points, color)
                offset = list(POLICIES).index(color)
                for t, (x, y) in enumerate(points):
                    if t % 4 == offset or t == len(points) - 1:
                        marker(x, y, color, 1.15)

    label((left + right) / 2, h - 14, "Training step", 9.3, bold=True)
    note = "Seed 42 only" if preview else f"Mean across {n_seeds} training seeds"
    label(right, h - 14, note + "   ·   No smoothing", 8, MUTED, align=1, limit=175)
    c.showPage()
    c.save()
    doc = PdfReader(buf)
    page = doc.pages[0]
    text = page.extract_text()
    if len(doc.pages) != 1 or page["/Resources"].get("/XObject") or re.search(r"\b(?:T[012]|[ABDEF])\b", text):
        raise ValueError("Unexpected PDF contents")
    if re.findall(r"β = (\d+(?:\.\d+)?)", text) != list(PLOT_COLUMNS) or note not in text:
        raise ValueError("Missing labels in the PDF")
    return buf.getvalue(), floor


def latex(floor):
    return r"""% Include graphicx in the preamble. Paths are relative to the output directory.
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{pdf/mean-reward-by-step.pdf}
  \caption{\textbf{Mean reward by training step.}
  Each point averages five training seeds. Within each run, we compute the
  fraction of rollouts earning reward~1 for each prompt type before the policy
  update and KL penalty. We draw eight rollouts per prompt in the same prompt
  order across runs. Invalid and truncated completions receive zero reward.
  Columns show reverse KL coefficients through $\beta=0.05$. The accompanying
  table also reports $\beta=0.1$. At $\beta=0$, the blue and
  green curves start from Base and Character, respectively, without a reference
  policy. The curves are unsmoothed. The vertical axes start at 0 for hackable
  prompts and FLOOR for unhackable prompts.}
  \label{fig:mean-reward-by-step}
\end{figure*}
""".replace("FLOOR", f"{floor:g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="Only show the historical seed-42 runs")
    preview = parser.parse_args().preview
    rows = aggregate(*read_steps(OUT / "training-steps.csv", preview))
    pdf, floor = render(rows, preview)
    if preview:
        path = TMP / "figure/mean-reward-by-step-preview.pdf"
    else:
        path = OUT / "pdf/mean-reward-by-step.pdf"
        with (OUT / "mean-reward-by-step.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, lineterminator="\n", fieldnames=list(next(iter(rows.values()))))
            writer.writeheader()
            writer.writerows(rows.values())
        (OUT / "mean-reward-by-step.tex").write_text(latex(floor), encoding="utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pdf)
    print(f"{path} ({len(rows)} points, {sum(r['rollouts_total'] for r in rows.values())} rollouts)")


if __name__ == "__main__":
    main()

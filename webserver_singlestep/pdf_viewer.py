"""Render ChemBart planner answers as PDFs, without loading the models."""

import argparse
import json
import re
import sys
import textwrap
from collections import deque
from io import BytesIO
from pathlib import Path

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Polygon, Rectangle, RegularPolygon
from PIL import Image
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D


INK = "#142f40"
MUTED = "#526a79"
TEAL = "#006d70"
RULE = "#d6e2e5"
GREEN = "#137849"
RED = "#bd303b"
WIDTH = 720
STEP_HEIGHT = 244
STEPS_PER_PAGE = 3


def read_answer(path):
    """Read the three labeled sections written by CB_Planner.save_to_file."""
    name, _, body = path.read_text(encoding="utf-8").partition("\n")
    summary, _, body = body.partition("\nsynthesis route:\n")
    tree, _, info = body.partition("\nreaction information per step:\n")
    if not info:
        raise ValueError("Expected a ChemBart answer with synthesis route and reaction information")
    summary, tree, info = map(json.loads, (summary, tree, info))
    if (not isinstance(summary, dict) or summary.get("success") not in (1, -1)
            or not isinstance(tree, dict) or len(tree) != 1 or not isinstance(info, dict)):
        raise ValueError("Invalid route status, target or reaction information")

    # Visit siblings before deeper precursors. A shared intermediate is drawn once.
    target = next(iter(tree))
    pending = deque(tree.items())
    seen = set()
    steps = []
    while pending:
        product, children = pending.popleft()
        if product in seen:
            continue
        seen.add(product)
        if isinstance(children, dict):
            reaction = info.get(product)
            if not isinstance(reaction, dict) or not isinstance(reaction.get("precursors"), str):
                raise ValueError(f"Missing reaction details for {product}")
            steps.append((product, reaction, children))
            pending.extend(children.items())
        elif children not in ("basic mol", "basic_molecule", "failed", "wrong smiles!"):
            raise ValueError(f"Invalid molecule status for {product}")
    return name, target, summary["success"] == 1, steps, tree[target]


def label(ax, x, y, text, size=11, color=INK, bold=False, align="left"):
    ax.text(x, y, text, fontsize=size, color=color, va="center", ha=align,
            fontweight="bold" if bold else "normal", parse_math=False)


def terminal_tag(ax, x, y, status):
    if status in ("basic mol", "basic_molecule"):
        text, color, background = "Buyable", GREEN, "#e2f5eb"
    elif status == "failed":
        text, color, background = "Dead", RED, "#fce8ea"
    else:
        return
    ax.text(x, y, text, fontsize=9, fontweight="bold", color=color, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.35", facecolor=background, edgecolor="none"))


def structure(ax, smiles, x, y, width, height):
    """Fit a high-resolution RDKit depiction in a box without stretching it."""
    if not smiles:
        label(ax, x, y, "None specified", 10, MUTED, align="center")
        return
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("Invalid SMILES")
        drawer = rdMolDraw2D.MolDraw2DCairo(-1, -1)
        drawer.drawOptions().scalingFactor = 64
        drawer.drawOptions().bondLineWidth = 4
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        image = Image.open(BytesIO(drawer.GetDrawingText()))
    except (ValueError, RuntimeError):
        # A failed target or an unparseable predicted reagent can still be reported.
        lines = textwrap.wrap(smiles, max(1, int(width / 6)))
        label(ax, x, y, "\n".join(lines), min(9, height / (1.5 * len(lines))),
              MUTED, align="center")
        return
    scale = min(width / image.width, height / image.height, 0.32)
    dx, dy = image.width * scale / 2, image.height * scale / 2
    ax.imshow(image, extent=(x - dx, x + dx, y + dy, y - dy), aspect="auto",
              origin="upper", interpolation="none")


def measurement(value, unit):
    return "—" if value is None else f"{value:.1f}{unit}"


def draw_step(ax, top, number, product, reaction, children):
    ax.add_patch(Rectangle((32, top), 656, 34, color="#edf5f5", lw=0))
    ax.add_patch(Rectangle((32, top), 4, 34, color=TEAL, lw=0))
    label(ax, 48, top + 17, f"Step {number}", 14, TEAL, True)
    label(ax, 340, top + 17, "Temperature", 10, MUTED)
    label(ax, 425, top + 17, measurement(reaction.get("temperature"), " °C"), 11, INK, True)
    label(ax, 550, top + 17, "Yield", 10, MUTED)
    label(ax, 590, top + 17, measurement(reaction.get("yield"), "%"), 11, INK, True)

    for x, title in [(149, "REACTANTS"), (365, "REAGENTS"), (581, "PRODUCT")]:
        label(ax, x, top + 53, title, 9, MUTED, True, "center")

    reactants = reaction["precursors"].split(".")
    row = 168 / len(reactants)
    for i, smiles in enumerate(reactants):
        y = top + 62 + i * row
        if i:
            label(ax, 149, y, "+", 15, TEAL, True, "center")
        status = children.get(smiles)
        if isinstance(status, str):
            structure(ax, smiles, 118, y + row / 2, 162, row * 0.84)
            terminal_tag(ax, 234, y + row / 2, status)
        else:
            structure(ax, smiles, 149, y + row / 2, 222, row * 0.84)

    structure(ax, reaction.get("reagents"), 365, top + 130, 174, 132)
    y = top + 207
    ax.plot([287, 435], [y, y], color=TEAL, lw=1.7)
    ax.add_patch(Polygon([(431, y - 5), (444, y), (431, y + 5)], color=TEAL))
    structure(ax, product, 581, top + 146, 210, 158)


def draw_page(name, target, success, steps, root, start):
    page_steps = steps[start:start + STEPS_PER_PAGE]
    top = 236 if start == 0 else 84
    height = top + (len(page_steps) * STEP_HEIGHT or 62) + 44
    fig = Figure(figsize=(WIDTH / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(height, 0))
    ax.set_axis_off()
    ax.add_patch(RegularPolygon((43, 34), 6, radius=11, fill=False, ec=TEAL, lw=2.5))
    label(ax, 63, 34, "ChemBart", 16, TEAL, True)
    label(ax, 170, 34, "Synthesis route", 15, INK)
    match = re.fullmatch(r"answers?_(\d+)_.*_route_(\d+)", name)
    if match:
        label(ax, 688, 34, f"Target {match[1]}   /   Route {match[2]}", 11, MUTED, align="right")
    ax.plot([32, 688], [60, 60], color=RULE, lw=1)

    if start == 0:
        label(ax, 32, 86, "Target molecule", 14, INK, True)
        terminal_tag(ax, 198, 86, root)
        structure(ax, target, 232, 162, 392, 120)
        ax.plot([452, 452], [86, 207], color=RULE, lw=1)
        label(ax, 482, 108, "Resolution status", 12, MUTED)
        color = GREEN if success else RED
        ax.plot(490, 145, "o", color=color, markersize=10)
        label(ax, 508, 145, "Success" if success else "Failure", 22, color, True)
        label(ax, 482, 182, f"{len(steps)} reaction step{'s' if len(steps) != 1 else ''}", 12)
        if not steps:
            message = "No reaction steps recorded."
            if root in ("basic mol", "basic_molecule"):
                message = "The target is already a building block."
            elif root == "wrong smiles!":
                message = "The target SMILES is invalid."
            label(ax, 32, top + 20, message, 12, MUTED)

    for i, step in enumerate(page_steps):
        draw_step(ax, top + i * STEP_HEIGHT, start + i + 1, *step)

    ax.plot([32, 688], [height - 42] * 2, color=RULE, lw=1)
    label(ax, 32, height - 21, "Predicted reaction conditions", 9, MUTED)
    pages = max(1, (len(steps) + STEPS_PER_PAGE - 1) // STEPS_PER_PAGE)
    label(ax, 688, height - 21, f"Page {start // STEPS_PER_PAGE + 1} of {pages}", 9, MUTED, align="right")
    return fig


def render_pdf(answer_file, output_dir):
    answer_file = Path(answer_file)
    name, target, success, steps, root = read_answer(answer_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / (answer_file.name + ".pdf")
    # Only write the output file once all pages have rendered successfully.
    buffer = BytesIO()
    with PdfPages(buffer, metadata={"Title": name}) as pdf:
        for start in range(0, max(1, len(steps)), STEPS_PER_PAGE):
            page = draw_page(name, target, success, steps, root, start)
            pdf.savefig(page, dpi=300)
            page.clear()
    output.write_bytes(buffer.getbuffer())
    return output


def render_directory(input_dir, output_dir):
    """Mirror subdirectories to keep identically named answers distinct."""
    if not input_dir.is_dir():
        raise ValueError(f"Not a directory: {input_dir}")
    rendered = skipped = 0
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() == ".pdf":
            continue
        try:
            destination = output_dir / path.parent.relative_to(input_dir)
            print(render_pdf(path, destination))
            rendered += 1
        except (ValueError, KeyError, TypeError, RuntimeError) as error:
            print(f"Skipping {path}: {error}", file=sys.stderr)
            skipped += 1
    print(f"Rendered {rendered} PDF(s), skipped {skipped} file(s).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--answer_file", type=Path, help="Planner answer file")
    source.add_argument("--input_dir", type=Path, help="Recursively convert all planner answers")
    parser.add_argument("--output_dir", required=True, type=Path, help="Directory for the PDFs")
    args = parser.parse_args()
    try:
        if args.input_dir is not None:
            render_directory(args.input_dir, args.output_dir)
        else:
            print(render_pdf(args.answer_file, args.output_dir))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

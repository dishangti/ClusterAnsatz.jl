"""Regenerate the manuscript figures at their final LaTeX inclusion widths."""

import argparse
from dataclasses import dataclass, field
from math import cos, radians, sin
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pikepdf

from typeset import Box, Placement, measure, render_overlay
from vector_source import extract_figure


HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
BODY_SIZE = 10  # TeX pt, as in arxiv.sty
SMALL_SIZE = 9
SWATCH_WIDTH = 13  # PDF bp
SWATCH_GAP = 4
LINE_SPACING = 12
BLACK = (0.0, 0.0, 0.0)
FIGURE_KINDS = {
    "eps_T_CCSD_subsample.pdf": "fitting",
    "lowrank_D.pdf": "mp2",
    "ABD_eps_sweep.pdf": "sweep",
    "im_evo_sampled.pdf": "sampled",
    "im_one_evo.pdf": "evolution",
    "im_one_evo_combined.pdf": "combined",
    "DF_Laplace_CPD.pdf": "mp2",
    "L2_eps_T_CCSD_subsample.pdf": "fitting",
    "L2_ABD_eps_sweep.pdf": "sweep",
    "L2_im_evo_sampled.pdf": "sampled",
    "L2_im_one_evo.pdf.pdf": "evolution",
    "L2_im_one_evo_combined.pdf": "combined",
}
# Legend wording of the pics/ originals that the paper replaces.
LEGEND_TEXT = {
    "Anal baseline": "Cluster-analysis baseline",
}
OFFSET =re.compile(r"1e[−-]([0-9]+)")
@dataclass(frozen=True)
class Rect:
    left: float
    bottom: float
    right: float
    top: float

    @property
    def width(self):
        return self.right - self.left

    @property
    def height(self):
        return self.top - self.bottom

    @property
    def center(self):
        return (self.left + self.right) / 2

    @property
    def middle(self):
        return (self.bottom + self.top) / 2


@dataclass(frozen=True)
class Panel:
    source: Rect
    target: Rect

    def x(self, x):
        return self.target.left + (x - self.source.left) * self.target.width / self.source.width

    def y(self, y):
        return self.target.bottom + (y - self.source.bottom) * self.target.height / self.source.height

    def drawing(self):
        sx = self.target.width / self.source.width
        sy = self.target.height / self.source.height
        dx, dy = self.x(0), self.y(0)
        # Include the outward axis ticks and half the spine stroke in the clip.
        area = self.source
        return (
            f"q {sx:.9f} 0 0 {sy:.9f} {dx:.6f} {dy:.6f} cm\n"
            f"{area.left - 4:.6f} {area.bottom - 4:.6f} "
            f"{area.width + 8:.6f} {area.height + 8:.6f} re W n\n/Plot Do Q\n"
        )


@dataclass(frozen=True)
class Annotation:
    box: Box
    x: float
    y: float
    align: float = 0.5  # left, center and right are 0, 0.5 and 1
    angle: int = 0
    center_height: bool = True

    def place(self, metrics):
        m = metrics[self.box]
        dx = -self.align * m.width
        dy = (m.depth - m.height) / 2 if self.center_height else 0
        angle = radians(self.angle)
        return Placement(
            self.box,
            self.x + dx * cos(angle) - dy * sin(angle),
            self.y + dx * sin(angle) + dy * cos(angle),
            self.angle,
        )


@dataclass
class Layout:
    width: float
    height: float = 0
    panels: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    ticks: list = field(default_factory=list)
    legends: list = field(default_factory=list)
    samples: list = field(default_factory=list)

    def label(self, tex, x, y, *, size=BODY_SIZE, color=BLACK, align=0.5,
              angle=0, center_height=True):
        self.labels.append(Annotation(Box(tex, size, color), x, y, align, angle, center_height))

    def legend(self, labels, left, right, top, columns=1, *, columnwise=False):
        if labels:
            self.legends.append((labels, left, right, top, columns, columnwise))

    def prepare(self):
        boxes = [label.box for label in self.labels]
        boxes.extend(tick.box for group, _ in self.ticks for tick in group)
        boxes.extend(legend_box(label) for group, *_ in self.legends for label in group)
        metrics = measure(boxes)
        labels = self.labels.copy()
        paths = [panel.drawing() for panel in self.panels]
        paths.extend(self.samples)
        for group, horizontal in self.ticks:
            labels.extend(space_ticks(group, horizontal, metrics))
        for group, left, right, top, columns, columnwise in self.legends:
            columns = min(columns, len(group))
            rows = (len(group) + columns - 1) // columns
            cells = [group[index * rows:(index + 1) * rows] if columnwise
                     else group[index::columns] for index in range(columns)]
            widths = [max(metrics[legend_box(label)].width for label in cell)
                      + SWATCH_WIDTH + SWATCH_GAP for cell in cells]
            gap = 7
            span = sum(widths) + (columns - 1) * gap
            if span > right - left:
                raise ValueError(f"Legend needs {span:.1f} bp in a {right - left:.1f} bp region")
            x = (left + right - span) / 2
            for cell, width in zip(cells, widths):
                for row, label in enumerate(cell):
                    y = top - row * LINE_SPACING
                    paths.append(label.swatch.paint(x, y, SWATCH_WIDTH))
                    labels.append(Annotation(legend_box(label), x + SWATCH_WIDTH + SWATCH_GAP, y, 0))
                x += width + gap
        placements = [label.place(metrics) for label in labels]
        verify_placements(placements, metrics, self)
        return paths, placements


def manuscript_figures():
    """Use the manuscript's 6.5 inch text block and its two 60% width figures."""
    return {name: 72 * 6.5 * (0.6 if kind == "sweep" else 1.0)
            for name, kind in FIGURE_KINDS.items()}


def source_panels(artwork):
    """Read the rectangular Matplotlib axes patches, excluding the page patch."""
    with pikepdf.open(artwork) as pdf:
        page = pdf.pages[0]
        width, height = map(float, page.MediaBox[2:])
        instructions = pikepdf.parse_content_stream(page)
        operators = [str(item.operator) for item in instructions]
        panels = []
        for start, operator in enumerate(operators):
            if operator != "m" or operators[start:start + 6] != ["m", "l", "l", "l", "h", "f"]:
                continue
            coordinates = [tuple(map(float, item.operands))
                           for item in instructions[start:start + 4]]
            xs, ys = (sorted(set(axis)) for axis in zip(*coordinates))
            if len(xs) == len(ys) == 2:
                panel = Rect(xs[0], ys[0], xs[1], ys[1])
                if width / 11 < panel.width < width and height / 10 < panel.height < height:
                    panels.append(panel)
    return panels


def legend_box(label):
    tex = LEGEND_TEXT.get(label.text, label.tex)
    sampling = re.fullmatch(r"(Full rank \d+|Rank \d+) with (\d+)% sampling", label.text)
    if sampling:
        tex = rf"{sampling[1]}, {sampling[2]}\%"
    if label.text == "CCSD Error":
        tex = "CCSD"
    return Box(tex, SMALL_SIZE, label.color)


def label_tex(label):
    if label.text == "State L2 Error":
        return r"State $L^2$ Error"
    if label.text == "t2 Relative Error":
        return r"$t_2$ Relative Error"
    return label.tex


def tick_groups(panel, labels, *, twin=False, sampling=False, decimal_fractions=False):
    """Associate tick labels with the source axes and map their centers to the new axes."""
    old, new = panel.source, panel.target
    horizontal, left, right = [], [], []
    tolerance = 1e-4
    for label in labels:
        tick = label.tick
        if tick is None:
            continue
        tex = label.tex
        fraction = re.fullmatch(r"([1-9])×10−1", label.text) if decimal_fractions else None
        if fraction:
            tex = f"0.{fraction[1]}"
        box = Box(tex, SMALL_SIZE, label.color)
        if (tick.side == "bottom" and abs(tick.y - old.bottom) < tolerance
                and old.left - tolerance <= tick.x <= old.right + tolerance):
            if not sampling or label.text not in {"0.05", "0.1", "0.15"}:
                horizontal.append(Annotation(box, panel.x(tick.x), new.bottom - 10))
        elif old.bottom - tolerance <= tick.y <= old.top + tolerance:
            if tick.side == "left" and abs(tick.x - old.left) < tolerance:
                left.append(Annotation(box, new.left - 5, panel.y(tick.y), 1))
            elif twin and tick.side == "right" and abs(tick.x - old.right) < tolerance:
                right.append(Annotation(box, new.right + 5, panel.y(tick.y), 0))
    return [(horizontal, True), (left, False), (right, False)]


def space_ticks(group, horizontal, metrics):
    """Use evenly spaced labels where a dense axis has more ticks than labels can fit."""
    position = (lambda tick: tick.x) if horizontal else (lambda tick: tick.y)
    ticks = sorted(group, key=position)

    def extent(tick):
        metric = metrics[tick.box]
        return metric.width if horizontal else metric.height + metric.depth

    for stride in range(1, len(ticks) + 1):
        selected = ticks[::stride]
        if all(position(b) - position(a) >= (extent(a) + extent(b)) / 2 + 2.5
               for a, b in zip(selected, selected[1:])):
            return selected
    return []


def in_panel_x(panel, label):
    return panel.source.left - 1 <= label.x + label.width / 2 <= panel.source.right + 1


def panel_row(source, left, right, bottom, gap, expected, *, aspect=1.0):
    if len(source) != expected:
        raise ValueError(f"Expected {expected} subplot axes, found {len(source)}")
    width = (right - left - gap * (expected - 1)) / expected
    height = width / aspect
    return [Panel(old, Rect(left + i * (width + gap), bottom,
                            left + i * (width + gap) + width, bottom + height))
            for i, old in enumerate(source)]


def shared_y(layout, panels, labels, *, right=False, lines=None):
    edge = max(panel.source.right for panel in panels) if right else min(panel.source.left for panel in panels)
    source = panels[-1].source if right else panels[0].source
    options = [label for label in labels if label.angle == 90
               and source.bottom <= label.y + label.width / 2 <= source.top
               and ((edge < label.x < edge + 52) if right else (edge - 60 < label.x < edge))]
    if len(options) != 1:
        raise ValueError(f"Expected a shared {'right' if right else 'left'} axis label, found {options}")
    label = options[0]
    titles = lines or (label_tex(label),)
    x = layout.width - 7.5 - (len(titles) - 1) * LINE_SPACING if right else 7.5
    y = panels[0].target.middle
    for index, tex in enumerate(titles):
        layout.label(tex, x + index * LINE_SPACING, y, angle=90, color=label.color)


def sweep_layout(width, axes, ordinary, legend):
    layout = Layout(width)
    boxes = [legend_box(label) for label in legend]
    metrics = measure(boxes)
    column = max(68, max(metrics[box].width for box in boxes) + SWATCH_WIDTH + SWATCH_GAP)
    legend_left = width - 4 - column
    layout.panels = panel_row(axes, 36, legend_left - 7, 31, 0, 1)
    panel, = layout.panels
    legend_top = panel.target.middle + (len(legend) - 1) * LINE_SPACING / 2
    layout.legend(legend, legend_left, width - 4, legend_top)
    layout.height = panel.target.top + 12
    shared_y(layout, layout.panels, ordinary)
    layout.label(r"$\varepsilon$", panel.target.center, panel.target.bottom - 25)
    layout.ticks.extend(tick_groups(panel, ordinary))
    return layout


def fitting_layout(width, axes, ordinary, legend):
    layout = Layout(width)
    layout.panels = panel_row(axes, 36, width - 9, 48, 9, 2, aspect=1.4)
    plot_top = layout.panels[0].target.top
    layout.height = plot_top + 53
    layout.label(r"Second-Order Subsampling-Fitting Error vs. $\varepsilon$", width / 2, plot_top + 43)
    shared_y(layout, layout.panels, ordinary)
    for panel in layout.panels:
        heading = []
        for label in ordinary:
            if (in_panel_x(panel, label) and not label.angle and label.y > panel.source.top
                    and not label.text.startswith("Second-Order")):
                heading.append(label.tex)
        mode, setup = heading
        layout.label(mode, panel.target.center, plot_top + 29)
        layout.label(setup, panel.target.center, plot_top + 14, size=SMALL_SIZE)
        layout.label(r"$\varepsilon$", panel.target.center, 23)
        layout.ticks.extend(tick_groups(panel, ordinary))
    layout.legend(legend[:len(legend) // 2], 5, width - 5, 8, 8)
    return layout


def twin_layout(kind, width, axes, ordinary, legend):
    mp2 = kind == "mp2"
    layout = Layout(width)
    layout.panels = panel_row(axes, 48, width - 47, 33, 53, 3)
    plot_top = layout.panels[0].target.top
    layout.height = plot_top + 56
    shared_y(layout, layout.panels, ordinary)
    shared_y(layout, layout.panels, ordinary, right=True)
    for panel in layout.panels:
        heading = [label for label in ordinary if in_panel_x(panel, label)
                   and not label.angle and label.y > panel.source.top
                   and not OFFSET.fullmatch(label.text)]
        if mp2:
            title, subtitle = heading
            molecule = re.search(r"for (LiH|H2O|H4) ", title.text)[1]
            layout.label(molecule_tex(molecule) + " (cc-pVTZ)", panel.target.center, plot_top + 25)
            layout.label(subtitle.tex, panel.target.center, plot_top + 11, size=SMALL_SIZE)
        else:
            title, = heading
            layout.label(title.tex, panel.target.center, plot_top + 18)
            offset, = [label for label in ordinary if in_panel_x(panel, label)
                       and OFFSET.fullmatch(label.text)]
            exponent = OFFSET.fullmatch(offset.text)[1]
            layout.label(rf"$\times10^{{-{exponent}}}$", panel.target.right + 5, plot_top + 7,
                         align=1, color=offset.color, size=SMALL_SIZE)
        layout.ticks.extend(tick_groups(panel, ordinary, twin=True, sampling=not mp2))
    x_title = next(label for label in ordinary if label.text.lower() in
                   {"rank ratio", "cpd rank ratio", "sampling ratio"})
    layout.label(x_title.tex, width / 2, 9)
    layout.legend(legend[:2] if mp2 else legend, 6, width - 6, plot_top + 45, 2)
    return layout


def molecule_tex(molecule):
    return {"LiH": "LiH", "H2O": r"H$_2$O", "H4": r"H$_4$"}[molecule]


def rank_legend(layout, entries, center, top, full_rank):
    """Pair the two initialization samples at each rank."""
    samples = {}
    for entry in entries:
        if entry.text in {"CCSD", "CCSD Error"}:
            continue
        match = re.fullmatch(r"Rank (\d+)(?: \(([\d.]+)%\))? (HF|DF)", entry.text)
        if not match:
            raise ValueError(f"Unexpected rank legend label {entry.text!r}")
        rank, mode = int(match[1]), match[3]
        if match[2] and float(match[2]) != round(100 * rank / full_rank, 2):
            raise ValueError(f"Incorrect rank percentage for {entry.text}")
        if bool(entry.swatch.line.dash) != (mode == "DF"):
            raise ValueError(f"Incorrect line style for {entry.text}")
        samples.setdefault(rank, {})[mode] = entry.swatch

    # Three dashes leave a full gap on each side of the center marker.
    rank_x, hf_x, df_x = center - 32, center + 8, center + 40
    for x, text in [(rank_x, "Rank"), (hf_x, "HF"), (df_x, "DF")]:
        layout.label(text, x, top, size=SMALL_SIZE)
    for index, rank in enumerate(sorted(samples), start=1):
        y = top - 10 * index
        share = round(100 * rank / full_rank, 2)
        cell = rf"\makebox[10bp][r]{{{rank}}}~\makebox[34bp][l]{{({share:g}\%)}}"
        layout.label(cell, rank_x, y, size=SMALL_SIZE)
        for mode, x in [("HF", hf_x), ("DF", df_x)]:
            swatch = samples[rank][mode]
            layout.samples.append(swatch.paint(x - 11.5, y, width=23, ink_scale=0.64))

    baseline, = [entry for entry in entries if entry.text in {"CCSD", "CCSD Error"}]
    y = top - 50
    layout.samples.append(baseline.swatch.paint(center - 25, y, width=23))
    layout.label("CCSD", center + 2, y, size=SMALL_SIZE, align=0)


def evolution_layout(kind, width, axes, ordinary, legend, *, wrap_y=False):
    if len(axes) != 6:
        raise ValueError(f"Expected six convergence panels, found {len(axes)}")
    combined = kind == "combined"
    lower = panel_row(axes[3:], 54, width - 12, 33, 36, 3)
    upper = panel_row(axes[:3], 54, width - 12, lower[0].target.top + 13, 36, 3)
    layout = Layout(width, upper[0].target.top + 94)
    layout.panels = [*upper, *lower]
    shared_y(layout, upper, ordinary, lines=("Absolute Energy", "Error (Ha)") if wrap_y else None)
    shared_y(layout, lower, ordinary, lines=("Per-Rank RMS", "Relative CI Error") if wrap_y else None)
    for panel in upper:
        heading, = [label for label in ordinary if in_panel_x(panel, label)
                    and label.y > panel.source.top and not label.angle]
        top = layout.height - 10
        if combined:
            layout.label(heading.tex, panel.target.center, top)
        else:
            molecule, details = heading.tex.split(" (", 1)
            layout.label(molecule, panel.target.center, top)
            layout.label(details.removesuffix(")"), panel.target.center, top - 13, size=SMALL_SIZE)
        entries = [label for label in legend if panel.source.left < label.x < panel.source.right]
        if combined:
            layout.legend(entries, panel.target.left - 12, panel.target.right + 7,
                          top - 14, columnwise=True)
        else:
            full_rank = int(re.search(r"Full Rank = (\d+)", heading.text)[1])
            rank_legend(layout, entries, panel.target.center, top - 26, full_rank)
    for panel in upper:
        layout.ticks.extend(tick_groups(panel, ordinary))
    for panel in lower:
        layout.ticks.extend(tick_groups(panel, ordinary, decimal_fractions=True))
    layout.label("Iteration", width / 2, 9)
    return layout


def label_bounds(placement, metrics):
    m = metrics[placement.box]
    angle = radians(placement.rotation)
    xs, ys = zip(*[(placement.x + x * cos(angle) - y * sin(angle),
                    placement.y + x * sin(angle) + y * cos(angle))
                   for x in (0, m.width) for y in (-m.depth, m.height)])
    return Rect(min(xs), min(ys), max(xs), max(ys))


def overlaps(a, b):
    return (min(a.right, b.right) - max(a.left, b.left) > 0.35
            and min(a.top, b.top) - max(a.bottom, b.bottom) > 0.35)


def verify_placements(placements, metrics, layout):
    placed = [(item.box.tex, label_bounds(item, metrics)) for item in placements]
    for index, (label, a) in enumerate(placed):
        if min(a.left, a.bottom, layout.width - a.right, layout.height - a.top) < 1:
            raise ValueError(f"Label {label!r} is too close to the PDF edge: {a}")
        if any(overlaps(a, panel.target) for panel in layout.panels):
            raise ValueError(f"Label {label!r} overlaps a plot panel: {a}")
        for other, b in placed[:index]:
            if overlaps(a, b):
                raise ValueError(f"Labels {label!r} and {other!r} overlap: {a}, {b}")


def assemble_pdf(output, artwork, overlay, paths, width, height):
    with pikepdf.open(artwork) as art, pikepdf.open(overlay) as words, pikepdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(width, height))
        page.Resources.XObject = pikepdf.Dictionary(
            Plot=pdf.copy_foreign(art.pages[0].as_form_xobject()),
            Labels=pdf.copy_foreign(words.pages[0].as_form_xobject()),
        )
        page.Contents = pdf.make_stream(("".join(paths) + "\n/Labels Do\n").encode("ascii"))
        pdf.docinfo["/Title"] = output.name
        pdf.save(output, deterministic_id=True)


def generate(source, width, output):
    kind = FIGURE_KINDS[source.name]
    with TemporaryDirectory(prefix="cc-figure-") as directory:
        artwork, overlay = (Path(directory) / name for name in ("artwork.pdf", "text.pdf"))
        figure = extract_figure(source, artwork)
        axes = source_panels(artwork)
        ordinary = [label for label in figure.labels if label.swatch is None]
        legend = [label for label in figure.labels if label.swatch is not None]
        if kind == "sweep":
            layout = sweep_layout(width, axes, ordinary, legend)
        elif kind == "fitting":
            layout = fitting_layout(width, axes, ordinary, legend)
        elif kind in {"mp2", "sampled"}:
            layout = twin_layout(kind, width, axes, ordinary, legend)
        else:
            layout = evolution_layout(kind, width, axes, ordinary, legend,
                                      wrap_y=source.name in {"im_one_evo.pdf", "im_one_evo_combined.pdf"})
        paths, placements = layout.prepare()
        render_overlay(overlay, width, layout.height, placements)
        assemble_pdf(output, artwork, overlay, paths, width, layout.height)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="*", help="PDF basenames, defaulting to all manuscript figures")
    parser.add_argument("--output", type=Path, default=HERE / "pdf", help="destination directory")
    args = parser.parse_args()
    widths = manuscript_figures()
    names = args.figures or list(widths)
    for name in names:
        if name not in widths:
            parser.error(f"not a figure included by the manuscript: {name}")
    args.output.mkdir(parents=True, exist_ok=True)
    for name in names:
        source = HERE / "source" / name
        if not source.exists():
            parser.error(f"Missing {source}. Run reproduce.py from the repository root first.")
        try:
            generate(source, widths[name], args.output / name)
        except ValueError as error:
            raise SystemExit(f"{name}: {error}") from error
        print(f"{name}  ({widths[name]:g} bp)  from {source.relative_to(PAPER)}")


if __name__ == "__main__":
    main()

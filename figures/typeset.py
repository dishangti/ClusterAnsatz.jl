"""Typeset figure labels with the fonts and point units used by the manuscript."""

from dataclasses import dataclass
from math import cos, radians, sin
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from typing import Iterable


# One TeX scaled point is 1/65536 pt. A PDF point is the TeX unit bp.
SP_TO_BP = 72 / (72.27 * 65536)

PREAMBLE = r"""
\documentclass{article}
\usepackage[T1]{fontenc}
\renewcommand{\rmdefault}{ptm}
\usepackage{amsfonts,amsmath,amssymb,bm,xcolor}
\input{glyphtounicode}
\pdfgentounicode=1
\pdfinfoomitdate=1
\pdftrailerid{}
\newbox\PlotLabelBox
\newcommand{\PlotLabelAt}[4]{%
  \setbox\PlotLabelBox=\hbox{%
    \kern#1bp\raise#2bp\hbox{%
      \pdfsave\pdfsetmatrix{#3}\rlap{#4}\pdfrestore}}%
  \wd\PlotLabelBox=0pt
  \ht\PlotLabelBox=0pt
  \dp\PlotLabelBox=0pt
  \box\PlotLabelBox
}
"""

METRIC_LINE = re.compile(r"^PlotMetrics (\d+) (-?\d+) (-?\d+) (-?\d+)$", re.MULTILINE)


@dataclass(frozen=True)
class Box:
    """A one-line LaTeX label with a size in TeX pt."""

    tex: str
    size: float = 10
    color: tuple[float, float, float] = (0, 0, 0)


@dataclass(frozen=True)
class Metrics:
    """Horizontal advance, height above baseline and depth below baseline in bp."""

    width: float
    height: float
    depth: float


@dataclass(frozen=True)
class Placement:
    """Place a label's left baseline origin in PDF bp, rotating counterclockwise."""

    box: Box
    x: float
    y: float
    rotation: float = 0


def _format_box(box: Box) -> str:
    rgb = ",".join(f"{component:.8f}" for component in box.color)
    return (
        rf"{{\normalfont\fontsize{{{box.size:g}}}{{{1.2 * box.size:g}}}"
        rf"\selectfont\color[rgb]{{{rgb}}}{box.tex}}}"
    )


def _compile(directory: Path, body: str) -> str:
    source = PREAMBLE + "\\begin{document}\n" + body + "\n\\end{document}\n"
    (directory / "labels.tex").write_text(source, encoding="utf-8")
    result = subprocess.run(
        [
            "pdflatex",
            "-no-shell-escape",
            "-file-line-error",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "labels.tex",
        ],
        cwd=directory,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode:
        raise RuntimeError("pdflatex failed while processing figure labels\n" + result.stdout[-4000:])
    return result.stdout


def measure(boxes: Iterable[Box]) -> dict[Box, Metrics]:
    """Measure a batch of TeX boxes with a single pdfLaTeX invocation."""

    unique_boxes = list(dict.fromkeys(boxes))
    if not unique_boxes:
        return {}

    lines = []
    for index, box in enumerate(unique_boxes):
        lines.append(rf"\setbox\PlotLabelBox=\hbox{{{_format_box(box)}}}")
        lines.append(
            rf"\typeout{{PlotMetrics {index} \number\wd\PlotLabelBox\space"
            r"\number\ht\PlotLabelBox\space\number\dp\PlotLabelBox}"
        )
    with TemporaryDirectory(prefix="paper-figure-metrics-") as directory:
        log = _compile(Path(directory), "\n".join(lines))
    metrics = {
        unique_boxes[int(index)]: Metrics(
            int(width) * SP_TO_BP, int(height) * SP_TO_BP, int(depth) * SP_TO_BP
        )
        for index, width, height, depth in METRIC_LINE.findall(log)
    }
    if len(metrics) != len(unique_boxes):
        raise RuntimeError("pdflatex did not report metrics for every figure label")
    return metrics


def render_overlay(
    path: Path, width: float, height: float, placements: Iterable[Placement]
) -> None:
    """Write a transparent vector PDF overlay whose width and height are in bp."""

    lines = [
        rf"\pdfpagewidth={width:.8f}bp",
        rf"\pdfpageheight={height:.8f}bp",
        r"\pdfhorigin=0pt",
        r"\pdfvorigin=0pt",
        r"\shipout\vbox to \pdfpageheight{\vss\hbox to \pdfpagewidth{%",
    ]
    for placement in placements:
        angle = radians(placement.rotation)
        cosine, sine = cos(angle), sin(angle)
        matrix = f"{cosine:.10f} {sine:.10f} {-sine:.10f} {cosine:.10f}"
        lines.append(
            rf"\PlotLabelAt{{{placement.x:.8f}}}{{{placement.y:.8f}}}"
            rf"{{{matrix}}}{{{_format_box(placement.box)}}}%"
        )
    lines.append(r"\hss}}")
    with TemporaryDirectory(prefix="paper-figure-labels-") as directory:
        temp = Path(directory)
        _compile(temp, "\n".join(lines))
        shutil.copyfile(temp / "labels.pdf", path)

"""Read the plotted paths and label positions from the manuscript's vector PDFs."""

from dataclasses import dataclass, replace
from math import atan2, degrees, hypot
from pathlib import Path
import re

import pikepdf

from legend_source import LegendSample, find_legends


IDENTITY = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
BLACK = (0.0, 0.0, 0.0)
GLYPH_NAMES = dict(zip(
    "zero one two three four five six seven eight nine".split(), "0123456789"
))
GLYPH_NAMES.update({
    "comma": ",", "epsilon": "ε", "equal": "=", "hyphen": "-",
    "lambda": "λ", "minus": "−", "multiply": "×", "parenleft": "(",
    "parenright": ")", "percent": "%", "period": ".", "space": " ",
})
# Matplotlib uses a separate Type 3 form for glyphs beyond the 8-bit encoding.
# Convert the DejaVu advance widths from its 2048 units per em.
FORM_ADVANCES = {"epsilon": 1107 / 2048, "lambda": 1212 / 2048, "minus": 1716 / 2048}
TEX_TEXT = {"%": r"\%", "−": r"\ensuremath{-}", "&": r"\&", "#": r"\#",
            "_": r"\_", "{": r"\{", "}": r"\}", "$": r"\$"}


@dataclass(frozen=True)
class Glyph:
    text: str
    x: float
    y: float
    size: float
    width: float
    italic: bool = False


@dataclass(frozen=True)
class Tick:
    """Where a tick meets the source axis, in PDF points."""

    x: float
    y: float
    side: str


@dataclass(frozen=True)
class Label:
    x: float
    y: float
    angle: float
    color: tuple[float, float, float]
    glyphs: tuple[Glyph, ...]
    swatch: LegendSample | None = None
    tick: Tick | None = None

    @property
    def text(self):
        return "".join(glyph.text for glyph in self.glyphs)

    @property
    def width(self):
        return max(glyph.x + glyph.width for glyph in self.glyphs)

    @property
    def size(self):
        return max(glyph.size for glyph in self.glyphs)

    @property
    def baseline(self):
        """Position of the principal glyph baseline, in local PDF coordinates."""
        return next(glyph.y for glyph in self.glyphs if glyph.size == self.size)

    @property
    def tex(self):
        return label_tex(self)


@dataclass(frozen=True)
class Figure:
    width: float
    height: float
    labels: tuple[Label, ...]


@dataclass(frozen=True)
class Font:
    glyphs: dict[int, str]
    widths: dict[int, float]
    italic: bool


def label_tex(label):
    """Restore the math and text from the visible Matplotlib label glyphs."""
    glyphs = label.glyphs
    text = label.text
    baseline = label.baseline
    offset_threshold = 0.05 * label.size

    def above(glyph):
        return glyph.y - baseline > offset_threshold

    def below(glyph):
        return baseline - glyph.y > offset_threshold

    def power_tex(power):
        base = "".join(glyph.text for glyph in power if not above(glyph))
        exp = "".join(glyph.text for glyph in power if above(glyph))
        base = base.replace("λ", r"\lambda").replace("×", r"\times ")
        exp = exp.replace("−", "-")
        if not exp.lstrip("-").isdigit() or not base.endswith("10"):
            raise ValueError(f"Unexpected scientific notation in {text}")
        return rf"\({base}^{{{exp}}}\)"

    if re.match(r"(?:[0-9]+×)?10", text) and any(above(glyph) for glyph in glyphs):
        return power_tex(glyphs)

    tokens = []
    index = 0
    while index < len(glyphs):
        glyph = glyphs[index]
        remaining = text[index:]
        if remaining.startswith("tiajb") and glyph.italic:
            script_glyphs = glyphs[index + 1:index + 5]
            subs = "".join(item.text for item in script_glyphs if below(item))
            sups = "".join(item.text for item in script_glyphs if above(item))
            if (subs, sups) != ("ij", "ab"):
                raise ValueError(f"Unexpected amplitude indices in {text}")
            tokens.append(r"\(t_{ij}^{ab}\)")
            index += 5
            continue
        if remaining.startswith(("Nocc", "Nvir")) and glyph.italic:
            tokens.append(rf"\(N_{{\mathrm{{{remaining[1:4]}}}}}\)")
            index += 4
            continue
        if remaining.startswith(("H2", "H4")) and below(glyphs[index + 1]):
            tokens.append(rf"H\textsubscript{{{remaining[1]}}}")
            index += 2
            continue
        if remaining.startswith("λ="):
            stop = text.index(")", index)
            tokens.append(power_tex(glyphs[index:stop]))
            index = stop
            continue
        if remaining.startswith(("L2 Error", "L2 error")):
            tokens.append(r"\(L^2\)")
            index += 2
            continue
        if glyph.text == "ε":
            tokens.append(r"\(\varepsilon\)")
        elif not (glyph.italic or above(glyph) or below(glyph)):
            tokens.append(TEX_TEXT.get(glyph.text, glyph.text))
        else:
            raise ValueError(f"Unrecognized raised, lowered, or italic glyph in {text}")
        index += 1
    return "".join(tokens)


def glyph_text(name):
    if len(name) == 1:
        return name
    return GLYPH_NAMES[name]


def read_font(font):
    if str(font.Subtype) != "/Type3":
        raise ValueError(f"Unexpected source font {font.BaseFont} ({font.Subtype})")
    glyphs = {}
    index = 0
    for item in font.Encoding.Differences:
        if isinstance(item, int):
            index = item
        else:
            glyphs[index] = glyph_text(str(item)[1:])
            index += 1
    widths = {index: float(width) / 1000
              for index, width in enumerate(font.Widths, start=int(font.FirstChar))}
    return Font(glyphs, widths, "Oblique" in str(font.BaseFont))


def compose(outer, inner):
    """Compose PDF transformations and map inner coordinates to outer coordinates."""
    a, b, c, d, e, f = outer
    p, q, r, s, t, u = inner
    return (a * p + c * q, b * p + d * q, a * r + c * s, b * r + d * s,
            a * t + c * u + e, b * t + d * u + f)


def numbers(operands):
    return tuple(float(operand) for operand in operands)


def operator(instruction):
    return str(instruction.operator)


def read_label(instructions, start, transform, color, fonts):
    # Matplotlib wraps each label in q cm BT ... ET [glyph forms] Q.
    matrix = numbers(instructions[start + 1].operands)
    a, b, _, _, x, y = compose(transform, matrix)
    if abs(hypot(a, b) - 1) > 1e-8:
        raise ValueError("Unexpected scaling in the source label matrix")
    glyphs = []
    index = start + 3
    line_x = line_y = cursor = 0.0
    while operator(instructions[index]) != "ET":
        instruction = instructions[index]
        op = operator(instruction)
        operands = instruction.operands
        if op == "Tf":
            font = fonts[str(operands[0])]
            size = float(operands[1])
        elif op == "Td":
            dx, dy = numbers(operands)
            line_x += dx
            line_y += dy
            cursor = line_x
        elif op in {"Tj", "TJ"}:
            runs = operands if op == "Tj" else operands[0]
            for run in runs:
                if isinstance(run, pikepdf.String):
                    for code in bytes(run):
                        width = font.widths[code] * size
                        glyphs.append(Glyph(font.glyphs[code], cursor, line_y,
                                            size, width, font.italic))
                        cursor += width
                else:
                    cursor -= float(run) * size / 1000
        else:
            raise ValueError(f"Unexpected text instruction {op}")
        index += 1

    index += 1
    while operator(instructions[index]) == "q":
        form_instructions = instructions[index:index + 4]
        if [operator(item) for item in form_instructions] != ["q", "cm", "Do", "Q"]:
            raise ValueError("Unexpected graphics in the source label")
        _, coords, draw, _ = form_instructions
        scale, b_glyph, c_glyph, scale_y, gx, gy = numbers(coords.operands)
        form = str(draw.operands[0])
        if not form.startswith("/F") or scale != scale_y or b_glyph or c_glyph:
            raise ValueError(f"Unexpected glyph form {form}")
        name = form.rsplit("-", 1)[-1]
        size = scale * 1000
        glyphs.append(Glyph(glyph_text(name), gx, gy, size,
                            FORM_ADVANCES[name] * size, "Oblique" in form))
        index += 4

    if operator(instructions[index]) != "Q" or not glyphs:
        raise ValueError("Incomplete source label")
    glyphs.sort(key=lambda glyph: (glyph.x, -glyph.y))
    return Label(x, y, degrees(atan2(b, a)), color, tuple(glyphs)), index + 1


def read_tick(instructions, start, transform, label):
    """Recover the line anchor before Matplotlib's numeric tick label."""
    if not re.fullmatch(r"[0-9.×−-]+", label.text):
        return None
    line = instructions[start - 4:start]
    if [operator(item) for item in line] != ["m", "l", "B", "w"]:
        return None
    x, y = numbers(line[0].operands)
    end_x, end_y = numbers(line[1].operands)
    dx, dy = round(end_x - x, 6), round(end_y - y, 6)
    if dx == 0 and abs(dy) in {2.0, 3.5}:
        side = "bottom" if dy < 0 else "top"
    elif dy == 0 and abs(dx) in {2.0, 3.5}:
        side = "left" if dx < 0 else "right"
    else:
        return None
    a, b, c, d, e, f = transform
    return Tick(a * x + c * y + e, b * x + d * y + f, side)


def extract_figure(source: Path, artwork: Path) -> Figure:
    """Return editable label data and write the preserved, text-free vector art."""
    with pikepdf.open(source) as pdf:
        if len(pdf.pages) != 1:
            raise ValueError(f"Expected a single figure page in {source}")
        page = pdf.pages[0]
        left, bottom, width, height = numbers(page.MediaBox)
        if left or bottom:
            raise ValueError(f"Expected a zero-origin figure page in {source}")
        fonts = {name: read_font(font) for name, font in page.Resources.Font.items()}
        instructions = pikepdf.parse_content_stream(page)
        swatches, omit = find_legends(instructions, page.Resources)
        transform, color = IDENTITY, BLACK
        stack = []
        geometry = []
        labels = []
        index = 0
        while index < len(instructions):
            instruction = instructions[index]
            op = operator(instruction)
            if op == "q" and is_label_start(instructions, index):
                start = index
                label, index = read_label(instructions, start, transform, color, fonts)
                labels.append(replace(label, swatch=swatches.get(start),
                                      tick=read_tick(instructions, start, transform, label)))
                continue
            if op == "q":
                stack.append((transform, color))
            elif op == "Q":
                transform, color = stack.pop()
            elif op == "cm":
                transform = compose(transform, numbers(instruction.operands))
            elif op == "g":
                color = numbers(instruction.operands) * 3
            elif op == "rg":
                color = numbers(instruction.operands)
            elif op == "cs":
                if str(instruction.operands[0]) != "/DeviceRGB":
                    raise ValueError(f"Unexpected source color space in {source}")
                color = BLACK
            elif op in {"BT", "ET"} or (op == "Do" and str(instruction.operands[0]).startswith("/F")):
                raise ValueError(f"A text instruction escaped label extraction in {source}")
            if index not in omit:
                geometry.append(instruction)
            index += 1

        page.Contents = pdf.make_stream(pikepdf.unparse_content_stream(geometry))
        del page.Resources["/Font"]
        for name in list(page.Resources.XObject.keys()):
            if name.startswith("/F"):
                del page.Resources.XObject[name]
        pdf.save(artwork)
        return Figure(width, height, tuple(labels))


def is_label_start(instructions, index):
    return [operator(item) for item in instructions[index + 1:index + 3]] == ["cm", "BT"]

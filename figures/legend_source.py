"""Extract the line and marker samples from Matplotlib's source PDF legends."""

from dataclasses import dataclass
from math import isclose


PATH_OPERATORS = {"m", "l", "c", "h", "re"}
PAINT_OPERATORS = {"S", "B", "f", "n"}
LINE_STYLE_OPERATORS = {"w", "d", "J", "j"}
ROUNDED_BOX = ("m", "l", "c", "l", "c", "l", "c", "l", "c", "h")


def _numbers(values):
    return tuple(map(float, values))


def _pdf_values(values):
    return " ".join(f"{value:.8f}".rstrip("0").rstrip(".") for value in values)


@dataclass(frozen=True)
class Appearance:
    width: float
    dash: tuple[float, ...]
    phase: float
    cap: int
    join: int
    stroke: tuple[float, ...]
    fill: tuple[float, ...]

    def commands(self, scale):
        stroke_op = "G" if len(self.stroke) == 1 else "RG"
        fill_op = "g" if len(self.fill) == 1 else "rg"
        return [
            f"{_pdf_values([self.width * scale])} w",
            f"[{_pdf_values(value * scale for value in self.dash)}] "
            f"{_pdf_values([self.phase * scale])} d",
            f"{self.cap} J",
            f"{self.join} j",
            f"{_pdf_values(self.stroke)} {stroke_op}",
            f"{_pdf_values(self.fill)} {fill_op}",
        ]


@dataclass(frozen=True)
class LegendSample:
    """A legend handle as painted in the source, with marker path relative to its center."""

    line: Appearance
    marker: tuple[tuple[str, tuple[float, ...]], ...] = ()
    marker_appearance: Appearance | None = None

    def paint(self, left, y, width=15.0, ink_scale=0.65):
        """Return a PDF program for a handle at (left, y) in final PDF points."""
        center = left + width / 2
        commands = ["q", *self.line.commands(ink_scale)]
        commands.extend((f"{_pdf_values([left, y])} m", f"{_pdf_values([center, y])} l",
                         f"{_pdf_values([left + width, y])} l", "S"))
        if self.marker_appearance is not None:
            commands.extend(self.marker_appearance.commands(ink_scale))
            for op, coords in self.marker:
                placed = [origin + value * ink_scale
                          for value, origin in zip(coords, (center, y) * 3)]
                commands.append(f"{_pdf_values(placed)} {op}" if placed else op)
            commands.append("B")
        commands.append("Q")
        return "\n".join(commands) + "\n"


@dataclass(frozen=True)
class PaintedPath:
    indices: tuple[int, ...]
    shape: tuple[tuple[str, tuple[float, ...]], ...]
    appearance: Appearance

    @property
    def bounds(self):
        x = [value for _, coords in self.shape for value in coords[::2]]
        y = [value for _, coords in self.shape for value in coords[1::2]]
        return min(x), min(y), max(x), max(y)


def _appearance(state):
    dash, phase = state["d"]
    return Appearance(float(state["w"][0]), _numbers(dash), float(phase),
                      int(state["J"][0]), int(state["j"][0]),
                      state["stroke"], state["fill"])


def _line_coordinates(path):
    if tuple(op for _, op, _ in path) != ("m", "l", "l"):
        return None
    (_, _, (left, y)), (_, _, (center, mid_y)), (_, _, (right, end_y)) = path
    if left < center < right and y == mid_y == end_y and isclose(left + right, 2 * center, abs_tol=2e-5):
        return left, center, right, y
    return None


def _label_anchor(instructions, operations, index):
    if operations[index:index + 3] != ["q", "cm", "BT"]:
        return None
    a, b, c, d, x, y = _numbers(instructions[index + 1].operands)
    if (a, b, c, d) != (1, 0, 0, 1):
        return None
    end = operations.index("ET", index + 3)
    size = max((float(instructions[i].operands[1])
                for i in range(index + 3, end) if operations[i] == "Tf"), default=0)
    return x, y, size


def _make_path(path, paint_index, state):
    return PaintedPath(
        (*[index for index, _, _ in path], paint_index),
        tuple((op, coords) for _, op, coords in path),
        _appearance(state),
    )


def find_legends(instructions, resources):
    """Return handles keyed by label's initial q and the artwork indices to omit."""
    operations = [str(instruction.operator) for instruction in instructions]
    alphas = {str(name): (float(value.get("/CA", 1)), float(value.get("/ca", 1)))
              for name, value in resources.ExtGState.items()}
    state = {"w": (1,), "d": ((), 0), "J": (0,), "j": (0,),
             "stroke": (0,), "fill": (0,), "alpha": (1, 1)}
    stack = []
    path = []
    candidate = None
    marker = None
    frame = None
    entries = {}
    omit = set()

    for index, (op, instruction) in enumerate(zip(operations, instructions)):
        values = instruction.operands
        if candidate is not None and index - candidate[1].indices[-1] > 35:
            candidate = None
        if op == "q":
            stack.append(state.copy())
            anchor = _label_anchor(instructions, operations, index) if candidate else None
            if anchor is None:
                continue
            (_, center, right, line_y), line, alpha = candidate
            x, y, size = anchor
            if not (isclose(x - right, 0.8 * size, abs_tol=2e-5)
                    and isclose(line_y - y, 0.35 * size, abs_tol=2e-5)):
                continue
            if alpha != (1, 1) or (marker and marker[1] != (1, 1)):
                raise ValueError("The source legend sample contains transparency")
            if marker is None:
                entries[index] = LegendSample(line.appearance)
            else:
                marker_path = marker[0]
                relative_marker = tuple(
                    (operator, tuple(value - origin for value, origin in zip(coords, (center, line_y) * 3)))
                    for operator, coords in marker_path.shape
                )
                entries[index] = LegendSample(line.appearance, relative_marker, marker_path.appearance)
                omit.update(marker_path.indices)
            omit.update(line.indices)
            if frame is not None:
                left, bottom, frame_right, top = frame.bounds
                if left < center < x < frame_right and bottom < y < line_y < top:
                    omit.update(frame.indices)
            candidate = None
        elif op == "Q":
            state = stack.pop()
        elif op in {"G", "RG", "CS"}:
            state["stroke"] = _numbers(values) if op != "CS" else (0, 0, 0)
        elif op in {"g", "rg", "cs"}:
            state["fill"] = _numbers(values) if op != "cs" else (0, 0, 0)
        elif op == "gs":
            state["alpha"] = alphas[str(values[0])]
        elif op in LINE_STYLE_OPERATORS:
            state[op] = tuple(values)
        elif op in PATH_OPERATORS:
            path.append((index, op, _numbers(values)))
        elif op in PAINT_OPERATORS:
            coordinates = _line_coordinates(path) if op == "S" and len(path) == 3 else None
            if coordinates:
                candidate = (coordinates, _make_path(path, index, state), state["alpha"])
                marker = None
            elif op == "B" and len(path) >= 4:
                if tuple(operator for _, operator, _ in path) == ROUNDED_BOX:
                    frame = _make_path(path, index, state)
                elif candidate is not None:
                    (_, center, _, line_y), _, _ = candidate
                    mark = _make_path(path, index, state)
                    left, bottom, right, top = mark.bounds
                    if left < center < right and bottom < line_y < top and right - left < 12 and top - bottom < 12:
                        marker = (mark, state["alpha"])
            path.clear()

    return entries, omit

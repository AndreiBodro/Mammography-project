"""Parsing of the DMID ``Metadata.xlsx`` annotation sheet.

The sheet starts with a legend describing each column and only then lists the findings, one row
per finding, so an image with two abnormalities appears twice. Column layout:

===  ==========================================================================
A    image reference number (``IMG001``, ...)
B    mammogram view: ``CCRT``, ``CCLT``, ``MLORT``, ``MLOLT``
C    background tissue: ``F`` fatty, ``G`` fatty-glandular, ``D`` dense-glandular
D    abnormality type: ``CALC``, ``CIRC``, ``SPIC``, ``MISC``, ``ARCH``, ``ASYM``, ``NORM``
E    class: ``B`` benign, ``M`` malignant, ``N`` undefined (empty for normals)
F,G  X, Y image coordinates of the centre of the abnormality
H    approximate radius in pixels of a circle enclosing the abnormality
===  ==========================================================================

Reading is done with the standard library (an .xlsx file is a zip of XML parts) so that the
notebooks can parse the sheet without depending on an Excel reader.
"""

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

# Only rows whose first cell looks like an image reference are findings; everything else is legend.
_IMAGE_ID = re.compile(r"IMG\d+")

NORMAL = "NORM"


@dataclass(frozen=True)
class Finding:
    """A single annotated finding. Normal images have one finding with ``abnormality == NORM``."""

    image_id: str
    view: str
    tissue: str
    abnormality: str
    severity: str
    x: float | None
    y: float | None
    radius: float | None

    @property
    def is_normal(self) -> bool:
        return self.abnormality == NORMAL

    @property
    def has_geometry(self) -> bool:
        return self.x is not None and self.y is not None and self.radius is not None


def _shared_strings(archive: zipfile.ZipFile) -> list[str]:
    """The table of de-duplicated strings that cells of type ``s`` index into."""
    if "xl/sharedStrings.xml" not in archive.namelist():
        return []
    root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
    return ["".join(t.text or "" for t in si.iter(f"{_NS}t")) for si in root.iter(f"{_NS}si")]


def _rows(archive: zipfile.ZipFile) -> list[dict[str, str]]:
    """Every sheet row as a ``{column letter: value}`` mapping, skipping empty cells."""
    strings = _shared_strings(archive)
    root = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))

    rows = []
    for row in root.iter(f"{_NS}row"):
        cells = {}
        for cell in row.iter(f"{_NS}c"):
            value = cell.find(f"{_NS}v")
            if value is None or value.text is None:
                continue
            text = strings[int(value.text)] if cell.get("t") == "s" else value.text
            column = re.match(r"([A-Z]+)", cell.get("r", ""))
            if column:
                cells[column.group(1)] = text.strip()
        rows.append(cells)
    return rows


def _number(raw: str | None) -> float | None:
    """Coordinates and radii are occasionally blank or non-numeric; treat those as missing."""
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def load_findings(path: str | Path) -> list[Finding]:
    """Read every finding from the metadata sheet, in sheet order."""
    with zipfile.ZipFile(path) as archive:
        rows = _rows(archive)

    findings = []
    for cells in rows:
        image_id = cells.get("A", "")
        if not _IMAGE_ID.fullmatch(image_id):
            continue
        findings.append(
            Finding(
                image_id=image_id,
                view=cells.get("B", ""),
                tissue=cells.get("C", ""),
                abnormality=cells.get("D", ""),
                severity=cells.get("E", ""),
                x=_number(cells.get("F")),
                y=_number(cells.get("G")),
                radius=_number(cells.get("H")),
            )
        )
    return findings


def image_labels(findings: list[Finding]) -> dict[str, str]:
    """Collapse findings to one binary label per image.

    An image is ``abnormal`` if it carries any non-``NORM`` finding, otherwise ``normal``. This is
    the target of the stage 2 classifier; benign vs malignant is left for a later stage because the
    two classes are too small to train on reliably at this dataset size.
    """
    labels = {}
    for finding in findings:
        if finding.is_normal:
            labels.setdefault(finding.image_id, "normal")
        else:
            # A single abnormal finding is enough, and overrides a NORM row for the same image.
            labels[finding.image_id] = "abnormal"
    return labels

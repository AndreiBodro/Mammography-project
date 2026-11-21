"""Laterality-aware segmentation of the Romanian radiology reports.

Both Romanian collections store their free text **per patient, not per breast**. Measured on the
adipose collection's 235 two-breast patients, the two rows of a patient carry byte-identical text in
235/235 ultrasound reports, 235/235 biopsy reports and 233/235 mammography reports. One narrative
covers both breasts::

    Sani adipos heterogeni. La unirea cadranelor superioare ale sanului stang opacitate cu contur
    spiculat, [...] Aspect inalt sugestiv de malignitate san stang

That single string is attached to the malignant left breast *and* to the healthy right one. Feeding
it to a breast-level model does two bad things at once: it leaks the sibling breast's diagnosis into
this row, and -- because the sibling row lands in a different fold unless the split is grouped by
patient -- it puts the test row's exact input text into the training set.

This module cuts the narrative into side-tagged spans so a breast-level model sees only its own
half. The markers are the phrases Romanian radiologists actually use to open a regional paragraph:
``San stang:``, ``Axila drept:``, ``Adenopatie axilara stg:``, ``Punctie biopsie mamara dr``. Note
that ``Sani`` (plural) is deliberately *not* a marker -- it introduces bilateral findings.
"""

import re
import unicodedata
from dataclasses import dataclass, field

LEFT = "L"
RIGHT = "R"
BOTH = "B"

# Romanian laterality tokens, including the abbreviations used in specimen headers.
# ``drt`` and ``stg`` are real abbreviations in these reports, not typos; omitting ``drt`` caused a
# nodal finding about the right axilla to be attributed to both breasts of patient 0198.
_LEFT_TOKENS = ("stang", "stanga", "stg", "stga", "sin")
_RIGHT_TOKENS = ("drept", "dreapta", "dreapt", "drt", "dr", "dext")

_SIDE_ALT = "|".join(sorted(_LEFT_TOKENS + _RIGHT_TOKENS, key=len, reverse=True))

# An anatomical or specimen word a laterality token may qualify. ``sanul``/``sanului`` are the
# definite-article forms; ``sani`` (plural) is excluded on purpose.
_REGION = (
    r"san|sanul|sanului|mamar|mamara|mamela|"
    r"axila|axilar|axilara|axilare|adenopatie|adenopatii|"
    r"ganglion|ganglioni|ganglionul|limfoganglion|limfoganglionara|"
    r"biopsie|biopunctat|punctie|cadran|cvadrant|regiune|regiunea"
)

# "<region> <side>" -- "san stang", "axila drept", "adenopatie axilara stg", "biopsie axilara dr"
_MARKER = re.compile(
    rf"\b(?:{_REGION})\b(?:\s+(?:{_REGION}))?[\s:,-]{{0,3}}\b(?:{_SIDE_ALT})\b",
    re.IGNORECASE,
)

# A bare side header, as used for numbered specimens: "2. stg:" / "dr:".
_BARE_HEADER = re.compile(rf"(?:^|\n)\s*\d*\.?\s*\b(?:{_SIDE_ALT})\b\s*:", re.IGNORECASE)

# A sentence/clause boundary. Reports use full stops, semicolons and newlines interchangeably.
_BOUNDARY = re.compile(r"(?<=[.;])\s+|\n+")

_SIDE_TOKEN = re.compile(rf"\b(?:{_SIDE_ALT})\b", re.IGNORECASE)


def strip_diacritics(text: str) -> str:
    """Fold Romanian diacritics so one pattern matches both accented and plain spellings."""
    decomposed = unicodedata.normalize("NFD", text or "")
    folded = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    # The cedilla variants do not always decompose; normalise the two that matter.
    return folded.replace("ş", "s").replace("ţ", "t")


def normalise(text: str) -> str:
    """Lowercase, diacritic-free form used for every pattern match in this package.

    Neither folding nor lowercasing changes string length, so offsets found on the normalised form
    transfer directly back to the original text.
    """
    return strip_diacritics(text).lower()


def side_of_token(token: str) -> str:
    """Map one laterality token to :data:`LEFT` or :data:`RIGHT`."""
    token = normalise(token).strip(" .:,-")
    return LEFT if token.startswith("st") or token == "sin" else RIGHT


def _sides_in(unit: str) -> set[str]:
    """Every laterality side named in one already-normalised text unit."""
    sides: set[str] = set()
    for pattern in (_MARKER, _BARE_HEADER):
        for match in pattern.finditer(unit):
            tokens = _SIDE_TOKEN.findall(match.group(0))
            if tokens:
                sides.add(side_of_token(tokens[-1]))
    return sides


@dataclass(frozen=True)
class Segmented:
    """A report split by laterality.

    ``spans`` maps :data:`LEFT` / :data:`RIGHT` / :data:`BOTH` to the text assigned to that side.
    ``markers`` records every marker found as ``(offset, side, matched text)``, so the segmentation
    is auditable rather than a black box -- the report needs to show this was checked, not asserted.
    """

    text: str
    spans: dict[str, str] = field(default_factory=dict)
    markers: tuple[tuple[int, str, str], ...] = ()

    def for_side(self, side: str, include_both: bool = True) -> str:
        """The text a breast on ``side`` is allowed to see.

        The bilateral span is included by default: it carries breast composition and technique,
        which apply to both breasts and leak nothing about either diagnosis.
        """
        parts = []
        if include_both and self.spans.get(BOTH):
            parts.append(self.spans[BOTH])
        if self.spans.get(side):
            parts.append(self.spans[side])
        return "\n".join(parts).strip()

    @property
    def is_lateralised(self) -> bool:
        """Whether any laterality marker was found at all."""
        return bool(self.markers)


def segment(text: str) -> Segmented:
    """Split one report into side-tagged spans.

    The text is cut into sentence-level units and each unit is assigned to the side(s) its
    laterality markers name. Two rules make this work on real reports:

    **Inheritance.** A unit with no marker of its own continues the previous section. Ultrasound
    reports rely on this -- ``San stang:`` opens a block whose following dash-prefixed lines carry
    no laterality token but plainly belong to the left breast. Units appearing before any marker
    have no side to inherit and become :data:`BOTH`.

    **Bilateral units go to both sides.** A sentence naming both breasts is duplicated into the left
    and right spans rather than arbitrarily assigned to one of them.
    """
    if not text or not text.strip():
        return Segmented(text=text or "")

    flat = normalise(text)

    markers: list[tuple[int, str, str]] = []
    for pattern in (_MARKER, _BARE_HEADER):
        for match in pattern.finditer(flat):
            tokens = _SIDE_TOKEN.findall(match.group(0))
            if tokens:
                markers.append((match.start(), side_of_token(tokens[-1]), match.group(0).strip()))
    # Overlapping patterns can report the same marker twice; keep one entry per offset.
    markers = sorted({offset: (offset, s, raw) for offset, s, raw in sorted(markers)}.values())

    # Cut into units, tracking each unit's offset so spans come from the original text.
    units: list[str] = []
    cursor = 0
    for boundary in _BOUNDARY.finditer(flat):
        if boundary.start() > cursor:
            units.append(text[cursor : boundary.start()])
        cursor = boundary.end()
    if cursor < len(text):
        units.append(text[cursor:])

    spans: dict[str, list[str]] = {LEFT: [], RIGHT: [], BOTH: []}
    current: set[str] | None = None
    for unit in units:
        stripped = unit.strip()
        if not stripped:
            continue
        sides = _sides_in(normalise(unit))
        if sides:
            current = sides
        for side in current or {BOTH}:
            spans[side].append(stripped)

    return Segmented(
        text=text,
        spans={side: "\n".join(parts).strip() for side, parts in spans.items() if parts},
        markers=tuple(markers),
    )

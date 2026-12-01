"""Loading the dense collection (RDBMC) from its ``metadata.csv``.

The sheet is **one row per lesion**, not per breast: 569 rows describe 448 breasts, because
``Histopathologic diagnosis`` is recorded for each lesion separately. Collapsing to the breast is
therefore an aggregation, and two of its rules matter:

**Adenopathy is a logical OR across a breast's lesion rows.** 12 breasts have rows that *disagree*
on whether ``Mass_Associated features`` lists axillary adenopathy. The feature is a property of the
axilla, not of the individual lesion, so a single mention is a positive; it is recorded as such and
the disagreement count is reported rather than quietly resolved.

**Blank is not negative.** ``Mass_Associated features`` is empty for all 197 breasts with
``Mass_Present = no``, which establishes that the field is only filled when a mass was assessed. A
breast with no mass is :data:`~src.schema.UNKNOWN`, and a negative requires a mass to have been
present and the flag to be absent.

The file is fetched without credentials -- see :func:`src.fetch.fetch_public_metadata`.
"""

import csv
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from src import paths
from src.schema import (
    NEGATIVE,
    POSITIVE,
    SOURCE_STRUCTURED,
    UNKNOWN,
    WORST_IS_MAX,
    Adenopathy,
    BreastRecord,
    Lesion,
    Pathology,
    Reports,
    parse_code,
)

COLLECTION = "dense"

def default_path() -> Path:
    """RDBMC's metadata sheet; override its location with ``MIRPR_RDBMC_DIR``."""
    return paths.rdbmc_metadata()

ASSOCIATED_FEATURES = "Mass_Associated features"

#: The label token inside the multi-categorical associated-features field.
_ADENOPATHY = re.compile(r"axillary\s+adenopathy", re.IGNORECASE)

_TRUE = {"yes", "true", "1"}
_FALSE = {"no", "false", "0"}


@dataclass(frozen=True)
class LoadReport:
    """What aggregation did, so the numbers can go in the technical report rather than be asserted."""

    rows: int
    breasts: int
    patients: int
    multi_lesion_breasts: int
    flag_disagreements: tuple[str, ...]
    classification: dict[str, int]
    adenopathy: dict[str, int]

    def summary(self) -> str:
        disagree = len(self.flag_disagreements)
        return (
            f"RDBMC: {self.rows} lesion rows -> {self.breasts} breasts over {self.patients} "
            f"patients ({self.multi_lesion_breasts} multi-lesion, {disagree} with a disagreeing "
            f"adenopathy flag)\n"
            f"  classification: {self.classification}\n"
            f"  adenopathy:     {self.adenopathy}"
        )


def _boolean(raw: str | None) -> bool | None:
    value = (raw or "").strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    return None


def _integer(raw: str | None) -> int | None:
    try:
        return int(float((raw or "").strip()))
    except (TypeError, ValueError):
        return None


def _label(rows: list[dict[str, str]]) -> Adenopathy:
    """The breast-level adenopathy label from its lesion rows.

    See the module docstring for why this is an OR and why blank is not a negative.
    """
    flagged = [r for r in rows if _ADENOPATHY.search(r.get(ASSOCIATED_FEATURES) or "")]
    if flagged:
        return Adenopathy(
            value=POSITIVE,
            source=SOURCE_STRUCTURED,
            evidence=(flagged[0].get(ASSOCIATED_FEATURES) or "").strip(),
        )

    # No flag. That is a negative only if a mass was actually there to be assessed.
    if any(_boolean(r.get("Mass_Present")) for r in rows):
        return Adenopathy(
            value=NEGATIVE,
            source=SOURCE_STRUCTURED,
            evidence="mass present, associated features do not list axillary adenopathy",
        )

    return Adenopathy(
        value=UNKNOWN,
        source=SOURCE_STRUCTURED,
        evidence="no mass present; associated features not assessed",
    )


def _lesion(rows: list[dict[str, str]]) -> Lesion:
    """The breast's coded mass description, gathered over its lesion rows.

    Values are de-duplicated and sorted so a breast's descriptor set does not depend on the order
    its lesions happen to appear in the sheet. ``Mass_Associated features`` is excluded by
    construction: it is the label. See :class:`src.schema.Lesion`.
    """

    def gathered(column: str) -> tuple[str, ...]:
        values = {(row.get(column) or "").strip() for row in rows}
        return tuple(sorted(value for value in values if value))

    return Lesion(
        localisations=gathered("Mass_Localization"),
        shapes=gathered("Mass_Shape"),
        margins=gathered("Mass_Margin"),
    )


#: Nottingham scores, each an integer 1 to 3 where 3 is the unfavourable end.
PATHOLOGY_ORDINAL = {
    "grade": "Nottingham classification_grade",
    "tubule_formation": "Nottingham classification_tubule formation",
    "nuclear_polymorphism": "Nottingham classification_nuclear polymorphism",
    "mitotic_count": "Nottingham classification_mitotic count",
}

#: Percentages, 0 to 100. ``ki67`` and ``cellularity`` are worse when higher; ``er_value``,
#: ``pr_value`` and ``tils`` are not, which is why :data:`src.schema.AVERAGED` exists.
PATHOLOGY_PERCENT = {
    "er_value": "Hormone receptors_ER_Value",
    "pr_value": "Hormone receptors_PR_Value",
    "ki67": "Hormone receptors_Ki67",
    "tils": "TILS",
    "cellularity": "Tumor cellularity",
}

#: Categorical columns, kept as the de-duplicated set over the breast's lesion rows.
PATHOLOGY_CATEGORICAL = {
    "er_present": "Hormone receptors_ER_Present",
    "pr_present": "Hormone receptors_PR_Present",
    "her2": "Hormone receptors_HER2",
    "e_cadherin": "Hormone receptors_E-cadherin",
    "invasiveness": "Invasiveness",
    "cancer_types": "Cancer type",
    "diagnoses": "Histopathologic diagnosis",
}


def _number(raw: str | None) -> float | None:
    """A percentage or score as a float, tolerating a stray ``%`` or a decimal comma."""
    cleaned = (raw or "").strip().rstrip("%").replace(",", ".").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def _pathology(rows: list[dict[str, str]]) -> Pathology:
    """The breast's biopsy histopathology, gathered over its lesion rows.

    Aggregation follows :data:`src.schema.WORST_IS_MAX` and :data:`src.schema.AVERAGED`: a field
    with a severity direction takes the worst value present, and a percentage without one takes the
    mean. 13 of the 114 cohort breasts have lesion rows that differ on at least one of these
    columns, so the rule is load-bearing rather than cosmetic.

    A column blank on every row of a breast stays ``None`` or ``()``. It is **not** imputed here:
    the modelling code carries missingness as its own indicator, because a biopsy that was never
    graded is a different case from an average-grade one.
    """
    values: dict[str, object] = {}

    for field_name, column in PATHOLOGY_ORDINAL.items():
        scores = [s for s in (_integer(row.get(column)) for row in rows) if s is not None]
        values[field_name] = max(scores) if scores else None

    for field_name, column in PATHOLOGY_PERCENT.items():
        numbers = [n for n in (_number(row.get(column)) for row in rows) if n is not None]
        if not numbers:
            values[field_name] = None
        elif field_name in WORST_IS_MAX:
            values[field_name] = max(numbers)
        else:
            values[field_name] = sum(numbers) / len(numbers)

    for field_name, column in PATHOLOGY_CATEGORICAL.items():
        present = {(row.get(column) or "").strip().lower() for row in rows}
        values[field_name] = tuple(sorted(value for value in present if value))

    return Pathology(**values)  # type: ignore[arg-type]


def load(path: Path | None = None) -> tuple[list[BreastRecord], LoadReport]:
    """Read ``metadata.csv`` and collapse its lesion rows to one record per breast."""
    path = path or default_path()
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if (row.get("Code") or "").strip()]

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["Code"].strip()].append(row)

    disagreements = [
        code
        for code, group in grouped.items()
        if len({bool(_ADENOPATHY.search(r.get(ASSOCIATED_FEATURES) or "")) for r in group}) > 1
    ]

    records = []
    for code, group in sorted(grouped.items()):
        patient, session, _class_token, side = parse_code(code)
        first = group[0]
        mass = [_boolean(r.get("Mass_Present")) for r in group]
        records.append(
            BreastRecord(
                collection=COLLECTION,
                local_patient_id=patient,
                session=session,
                side=side,
                code=code,
                classification=(first.get("Classification") or "").strip(),
                adenopathy=_label(group),
                reports=Reports(
                    mammography=(first.get("Mammography report_Original") or "").strip(),
                    ultrasound=(first.get("Ultrasound report_Original") or "").strip(),
                    biopsy="",  # RDBMC publishes no biopsy narrative, only coded histopathology
                ),
                age=_integer(first.get("Age")),
                birads=(first.get("BI-RADS score") or "").strip(),
                composition=(first.get("Breast composition") or "").strip(),
                mass_present=True if any(mass) else (False if any(m is False for m in mass) else None),
                lesion_rows=len(group),
                lesion=_lesion(group),
                pathology=_pathology(group),
            )
        )

    report = LoadReport(
        rows=len(rows),
        breasts=len(records),
        patients=len({r.patient_id for r in records}),
        multi_lesion_breasts=sum(1 for g in grouped.values() if len(g) > 1),
        flag_disagreements=tuple(sorted(disagreements)),
        classification=dict(Counter(r.classification for r in records)),
        adenopathy=dict(Counter(r.adenopathy.value for r in records)),
    )
    return records, report

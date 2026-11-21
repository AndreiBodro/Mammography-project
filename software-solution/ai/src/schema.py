"""The canonical breast-level record both Romanian collections map onto.

The two collections describe the same clinical reality with different mechanisms, and the whole
point of this module is to make that difference explicit rather than let it leak into the modelling
code:

====================  =============================  ==============================
                      dense (RDBMC)                  adipose (RABMC)
====================  =============================  ==============================
clinical metadata     ``metadata.csv`` in the set    a separate Google Sheet
structured lesion     ``Mass_*`` columns             absent
adenopathy label      ``Mass_Associated features``   mined from free text
rows per breast       one per *lesion*               one per breast (with duplicates)
licence               CC BY 4.0                      unknown
====================  =============================  ==============================

Two invariants this module enforces, both of which are silent data corruption if got wrong:

**Patient ids are namespaced.** Both collections number patients from ``0001`` and 203 of the
4-digit ids appear in both, but the collections are disjoint by breast density, so those are
different people. :attr:`BreastRecord.patient_id` is therefore ``"{collection}-{local id}"`` and is
the only thing that may be used as a grouping key. Grouping on the bare 4-digit prefix would merge
203 pairs of strangers into single cross-validation groups.

**A missing label is not a negative.** In RDBMC ``Mass_Associated features`` is empty for all 197
breasts with no mass, so blank means *not assessed*. :data:`UNKNOWN` is a distinct third value and
must be excluded from a cohort rather than folded into :data:`NEGATIVE`.
"""

from dataclasses import dataclass, field
from functools import cached_property

from src.reports import BOTH, Segmented, segment, strip_diacritics

#: Adenopathy label values. ``UNKNOWN`` means *not assessed*, never *absent*.
POSITIVE = "positive"
NEGATIVE = "negative"
UNKNOWN = "unknown"

#: Where an adenopathy label came from, in descending order of trust.
SOURCE_STRUCTURED = "structured"  # RDBMC's curated Mass_Associated features field
SOURCE_HISTOLOGY = "histology"  # an ipsilateral nodal specimen read in the biopsy report
SOURCE_IMAGING = "imaging"  # ipsilateral axillary findings in the ultrasound report
SOURCE_NONE = "none"

#: Breast-level clinical classification, shared by both collections.
MALIGNANT = "malignant"
BENIGN = "benign"
HEALTHY = "healthy"

#: Maps the class token inside ``Code`` to the spelled-out classification.
CLASS_TOKEN = {"M": MALIGNANT, "B": BENIGN, "H": HEALTHY}


@dataclass(frozen=True)
class Reports:
    """The free text attached to a breast -- which is in fact attached to its *patient*.

    Every field here is patient-level in both collections: the two breasts of one patient carry
    byte-identical strings. Use :meth:`BreastRecord.text_for_side` rather than these raw fields, or
    the sibling breast's findings travel with this record. See :mod:`src.reports`.
    """

    mammography: str = ""
    ultrasound: str = ""
    biopsy: str = ""

    def __bool__(self) -> bool:
        return bool(self.mammography or self.ultrasound or self.biopsy)


@dataclass(frozen=True)
class Adenopathy:
    """An axillary-adenopathy label with its provenance.

    ``evidence`` keeps the span of text or the field value the label was read from, so every single
    label in the cohort can be traced back to its source and hand-checked. At this cohort size the
    labels get audited, not trusted.
    """

    value: str = UNKNOWN
    source: str = SOURCE_NONE
    evidence: str = ""
    #: Whether the evidence sentence was attributable to this breast's own side.
    #: ``False`` means it came from bilateral text -- a nodal statement with no laterality token,
    #: which is therefore assigned to both breasts of the patient and may belong to the other one.
    #: Patient 0040's "ganglion suspect cu corticala de 5,5mm" is the example: it names no side, so
    #: it lands on both breasts though the node is plainly ipsilateral to the malignant one. These
    #: labels are reported separately rather than silently trusted.
    lateralised: bool = True

    @property
    def is_known(self) -> bool:
        return self.value in (POSITIVE, NEGATIVE)

    @property
    def target(self) -> int | None:
        """1 for positive, 0 for negative, ``None`` if unassessed."""
        if self.value == POSITIVE:
            return 1
        if self.value == NEGATIVE:
            return 0
        return None


@dataclass(frozen=True)
class BreastRecord:
    """One breast of one patient at one examination -- the unit of annotation and of prediction.

    The axilla is ipsilateral to the breast that drains into it, which is why the breast rather than
    the patient is the right unit for this task.
    """

    collection: str
    local_patient_id: str
    session: str
    side: str
    code: str
    classification: str
    adenopathy: Adenopathy = field(default_factory=Adenopathy)
    reports: Reports = field(default_factory=Reports)
    age: int | None = None
    birads: str = ""
    composition: str = ""
    mass_present: bool | None = None
    lesion_rows: int = 1

    @property
    def patient_id(self) -> str:
        """The namespaced patient id -- the **only** valid grouping key. See the module docstring."""
        return f"{self.collection}-{self.local_patient_id}"

    @property
    def breast_id(self) -> str:
        """A globally unique identifier for this breast, stable across both collections."""
        return f"{self.collection}-{self.code}"

    @property
    def is_malignant(self) -> bool:
        return self.classification == MALIGNANT

    @cached_property
    def segmented(self) -> dict[str, Segmented]:
        """Each report, split by laterality. Computed once per record."""
        return {
            "mammography": segment(self.reports.mammography),
            "ultrasound": segment(self.reports.ultrasound),
            "biopsy": segment(self.reports.biopsy),
        }

    def text_for_side(self, which: str, include_bilateral: bool = True) -> str:
        """The portion of report ``which`` that belongs to *this* breast.

        This is the accessor modelling code should use. Reading :attr:`reports` directly hands the
        model its sibling breast's diagnosis, which on the adipose collection means the test row's
        input text was verbatim in training unless the split is grouped by patient.
        """
        return self.segmented[which].for_side(self.side, include_both=include_bilateral)

    def features_text(self, include_biopsy: bool) -> str:
        """The concatenated, side-restricted text available as model input.

        ``include_biopsy`` is deliberately explicit and has no default. The biopsy report is a
        histopathology *result*: it is admissible input for the adenopathy task, where malignancy is
        a cohort condition, but it is the label itself for predicting malignant/benign/healthy, and
        215 of the 350 adipose biopsy reports name no side at all, so attributing them needs the
        class token -- circular for that task. Callers must state which task they are in.
        """
        parts = [self.text_for_side("mammography"), self.text_for_side("ultrasound")]
        if include_biopsy:
            parts.append(self.text_for_side("biopsy"))
        return "\n\n".join(_deduplicate(parts)).strip()

    @property
    def has_lateralised_text(self) -> bool:
        """Whether any report could be split by side at all.

        A record whose text is bilateral-only still yields the shared preamble, but carries no
        side-specific findings; worth reporting as a coverage figure rather than hiding.
        """
        return any(
            s.is_lateralised for s in self.segmented.values() if s.text.strip()
        )

    @property
    def bilateral_only_text(self) -> bool:
        """Whether every filled report for this breast failed to lateralise."""
        filled = [s for s in self.segmented.values() if s.text.strip()]
        return bool(filled) and all(set(s.spans) == {BOTH} for s in filled)


def _deduplicate(parts: list[str]) -> list[str]:
    """Drop any part wholly contained in another, preserving order.

    RDBMC's ``Ultrasound report_Original`` is not an ultrasound report: it is a *combined* field
    holding the mammography narrative followed by an ultrasound section. For 16 of the 101 dense
    breasts with both fields filled, one string contains the other outright. Concatenating them
    would double every term in the shared portion, which inflates its TF-IDF weight for those
    records only -- a silent, record-dependent reweighting of the features.
    """
    cleaned = [p.strip() for p in parts if p and p.strip()]
    kept = []
    for index, part in enumerate(cleaned):
        folded = strip_diacritics(part).lower()
        if any(
            folded in strip_diacritics(other).lower()
            for other_index, other in enumerate(cleaned)
            if other_index != index and len(other) > len(part)
        ):
            continue
        kept.append(part)
    return kept


def parse_code(code: str) -> tuple[str, str, str, str]:
    """Split a ``Code`` into ``(patient, session, class token, side)``.

    Both collections use ``{patient}_{session}_{class}_{side}``, e.g. ``0116_1_M_L``. The format is
    validated rather than assumed: a silently mis-split code would scramble both the grouping key
    and the laterality, and neither failure is visible in a metric.
    """
    parts = code.strip().split("_")
    if len(parts) != 4:
        raise ValueError(f"malformed Code {code!r}: expected four underscore-separated parts")
    patient, session, class_token, side = parts
    if not (len(patient) == 4 and patient.isdigit()):
        raise ValueError(f"malformed Code {code!r}: patient id {patient!r} is not four digits")
    if class_token not in CLASS_TOKEN:
        raise ValueError(f"malformed Code {code!r}: unknown class token {class_token!r}")
    if side not in ("L", "R"):
        raise ValueError(f"malformed Code {code!r}: unknown side {side!r}")
    return patient, session, class_token, side

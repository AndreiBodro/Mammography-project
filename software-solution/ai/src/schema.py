"""The canonical breast-level record both Romanian collections map onto.

The two collections describe the same clinical reality with different mechanisms, and the whole
point of this module is to make that difference explicit rather than let it leak into the modelling
code:

====================  =============================  ==============================
                      dense (RDBMC)                  adipose (RABMC)
====================  =============================  ==============================
clinical metadata     ``metadata.csv`` in the set    a separate Google Sheet
structured lesion     ``Mass_*`` columns             absent
biopsy pathology      ``Nottingham_*``, receptors    absent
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


#: Quadrant codes that project into the **upper** half of an MLO view, and into the lower half.
#: Inner and outer are not separable in a single oblique projection, so only the vertical axis is
#: used; the remaining codes (``OQ``, ``IQ``, ``CQ``, ``retromammary``, ``dispersed``, ``axilla``,
#: ``entire breast``) carry no vertical information and are left unassigned rather than guessed.
UPPER_QUADRANTS = frozenset({"UOQ", "UIQ", "UQ"})
LOWER_QUADRANTS = frozenset({"LOQ", "LIQ", "LQ"})


@dataclass(frozen=True)
class Lesion:
    """How the radiologist coded this breast's mass, aggregated over its lesion rows.

    **These are inputs, and the adenopathy flag is not.** ``Mass_Associated features`` is the label
    and never appears here. Shape, margin, localisation and BI-RADS are separate columns describing
    the primary tumour, which is exactly the evidence a radiologist uses to judge nodal risk, so
    they are admissible. One caveat is recorded rather than assumed: a single cohort breast is
    localised ``axilla``, and it is a **negative**, so the field is not a disguised label.

    Localisation is kept as the full set of codes across the breast's lesion rows, because 8 of 114
    breasts have lesions in both halves and collapsing those to one value would invent a precision
    the sheet does not have.
    """

    localisations: tuple[str, ...] = ()
    shapes: tuple[str, ...] = ()
    margins: tuple[str, ...] = ()

    @property
    def vertical_band(self) -> str:
        """``upper``, ``lower``, ``mixed`` or ``unlocalised`` -- the MLO-projectable part.

        This is the annotation the saliency test in :mod:`src.gradcam` is scored against, so it is
        deliberately conservative: a breast counts as ``upper`` only if no lesion of it sits low.
        """
        values = set(self.localisations)
        upper, lower = bool(values & UPPER_QUADRANTS), bool(values & LOWER_QUADRANTS)
        if upper and lower:
            return "mixed"
        if upper:
            return "upper"
        if lower:
            return "lower"
        return "unlocalised"


#: Histopathology fields whose scale runs from better to worse, so the **worst** lesion governs the
#: breast. Clinical reporting works the same way: a breast carrying a grade 1 and a grade 3 lesion
#: is managed as grade 3, not as grade 2.
WORST_IS_MAX = (
    "grade",
    "tubule_formation",
    "nuclear_polymorphism",
    "mitotic_count",
    "ki67",
    "cellularity",
)

#: Histopathology percentages with no shared severity direction, averaged over the breast's lesion
#: rows instead. Low ER is the unfavourable end and high TILs is the favourable one, so a single
#: ``max`` rule would mean two opposite things in two columns.
AVERAGED = ("er_value", "pr_value", "tils")


@dataclass(frozen=True)
class Pathology:
    """The **biopsy** histopathology of this breast's tumour, as RDBMC codes it.

    These are the fields a clinician actually weighs when estimating nodal risk, and they are the
    half of ``metadata.csv`` no model in this project has read. Grade, receptor status, HER2 and
    Ki-67 are the inputs of the published sentinel-node nomograms, which is the same prediction
    problem as this one approached from pathology rather than from pixels.

    **Why they are admissible, which turns on when things were measured rather than on content.**
    The label is ``Mass_Associated features``, which the collection documents as *"associated
    imaging features"* with ``axillary adenopathy`` as one of its values. It is an observation made
    at the mammogram, and it never appears here. The pathology columns are filed under *"Information
    included for biopsy-confirmed malignant cases"*, so they are produced by a biopsy, which happens
    *after* the mammogram that carries the label.

    That ordering sounds disqualifying and is not, because of how the cohort is defined. Membership
    requires ``Classification = malignant``, which is itself histopathologically confirmed, so the
    biopsy has already happened for **every breast the model is ever asked about**. The decision
    this supports is the one taken between biopsy and surgery, which is exactly when nodal status
    matters, since it chooses sentinel-node biopsy over axillary dissection. Pathology is available
    at that moment by construction.

    **The one thing the sheet does not settle:** whether these values were read from the diagnostic
    core biopsy or from the resection specimen. The former is unambiguous. The latter would be
    contemporaneous with a surgical nodal assessment, which would not make the field the label but
    would narrow what a model built on it could be deployed to do. It is a question for the
    collection's authors, and until it is answered the result here is reported with the caveat
    attached rather than without it.

    One borderline value is recorded rather than hidden, as with :class:`Lesion`'s ``axilla``
    caveat: a single cohort breast is coded cancer type ``metastasis``, and that breast is a
    **negative**, so the column is not a disguised label.

    **Coverage is good but not complete:** grade and the receptor panel land on 101 to 107 of the
    114 cohort breasts, invasiveness and diagnosis on 113. Missingness is carried as its own
    indicator column by the modelling code rather than imputed away, because a breast whose biopsy
    was never graded is a different kind of case, not a breast of average grade.

    Categorical columns are kept as the de-duplicated set across the breast's lesion rows, exactly
    as :class:`Lesion` keeps shape and margin, so ``equivocal|negative`` survives as the two values
    it is instead of being collapsed to an invented severity order. Numeric columns follow
    :data:`WORST_IS_MAX` and :data:`AVERAGED`.
    """

    grade: int | None = None
    tubule_formation: int | None = None
    nuclear_polymorphism: int | None = None
    mitotic_count: int | None = None
    er_value: float | None = None
    pr_value: float | None = None
    ki67: float | None = None
    tils: float | None = None
    cellularity: float | None = None
    er_present: tuple[str, ...] = ()
    pr_present: tuple[str, ...] = ()
    her2: tuple[str, ...] = ()
    e_cadherin: tuple[str, ...] = ()
    invasiveness: tuple[str, ...] = ()
    cancer_types: tuple[str, ...] = ()
    diagnoses: tuple[str, ...] = ()

    @property
    def is_graded(self) -> bool:
        """Whether this breast has a Nottingham grade, the field the branch leans on."""
        return self.grade is not None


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
    lesion: Lesion = field(default_factory=Lesion)
    pathology: Pathology = field(default_factory=Pathology)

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

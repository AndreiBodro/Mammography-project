"""Loading the adipose collection (RABMC) from its metadata spreadsheet.

Unlike the dense collection, the adipose set ships no clinical metadata inside the Kaggle dataset.
The annotations live in a separate Google Sheet, published read-only by the course, exportable as
CSV. Its shape differs from RDBMC in three ways that all need handling:

**A three-line header.** Row 1 holds the column names, row 3 labels two unnamed columns as
``Data nasterii`` (date of birth) and ``Data examinarii`` (examination date). Data starts at row 4.

**Exact duplicate rows.** 602 data rows describe 532 breasts. 59 codes repeat, and for 58 of them
every field is byte-identical -- spreadsheet duplication, not extra information. They are collapsed
and counted.

**No structured lesion fields.** There is no ``Mass_*`` family and no associated-features column, so
the adenopathy label must be mined from the free text by :mod:`src.labels`, after
:mod:`src.reports` has restricted that text to the correct side.

Licensing note: the Kaggle entry for this collection states its licence as "Unknown" and ships an
empty README. Nothing derived from it should be committed or redistributed until the owner confirms
terms, and the technical report must say so rather than imply a licence.
"""

import csv
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from src import labels, paths
from src.schema import (
    SOURCE_HISTOLOGY,
    SOURCE_IMAGING,
    UNKNOWN,
    Adenopathy,
    BreastRecord,
    Reports,
    parse_code,
)

COLLECTION = "adipose"

def default_path() -> Path:
    """The adipose metadata sheet; override its location with ``MIRPR_RABMC_DIR``."""
    return paths.rabmc_metadata()

#: Published export of the course's metadata sheet, for :func:`src.fetch`-style refresh.
SHEET_ID = "1gawjeHl1pnKJKeMtwB6n2UG1WJF_yUKrigP63mgkYY4"
SHEET_CSV_URL = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=csv"

#: Zero-based column positions. The sheet has two unnamed date columns, so names alone are unsafe.
COL_CODE = 0
COL_BIRTH = 1
COL_EXAM = 2
COL_AGE = 3
COL_BREAST = 4
COL_TISSUE = 5
COL_COMPOSITION = 6
COL_CLASSIFICATION = 7
COL_BIRADS = 8
COL_MAMMOGRAPHY = 9
COL_ULTRASOUND = 10
COL_BIOPSY = 11

_CODE = re.compile(r"^\d{4}_")


@dataclass(frozen=True)
class LoadReport:
    """What loading did, for the technical report."""

    rows: int
    breasts: int
    patients: int
    duplicate_codes: int
    identical_duplicates: int
    classification: dict[str, int]
    histology: dict[str, int]
    imaging: dict[str, int]

    def summary(self) -> str:
        return (
            f"RABMC: {self.rows} sheet rows -> {self.breasts} breasts over {self.patients} "
            f"patients ({self.duplicate_codes} repeated codes, {self.identical_duplicates} of them "
            f"byte-identical)\n"
            f"  classification:  {self.classification}\n"
            f"  histology label: {self.histology}\n"
            f"  imaging label:   {self.imaging}"
        )


def _cell(row: list[str], index: int) -> str:
    return row[index].strip() if index < len(row) else ""


def _integer(raw: str) -> int | None:
    try:
        return int(float(raw))
    except (TypeError, ValueError):
        return None


def _extract(record: BreastRecord, which: str, extractor) -> Adenopathy:
    """Run one label extractor, recording whether the result survives dropping bilateral text.

    Re-running on the side-only span is how :attr:`~src.schema.Adenopathy.lateralised` is
    determined: if the label disappears once the shared preamble is removed, it rests on text that
    names no side and may describe the other breast.
    """
    with_shared = extractor(record.text_for_side(which, include_bilateral=True))
    if not with_shared.is_known:
        return with_shared

    side_only = extractor(record.text_for_side(which, include_bilateral=False))
    return Adenopathy(
        value=with_shared.value,
        source=with_shared.source,
        evidence=with_shared.evidence,
        lateralised=side_only.value == with_shared.value,
    )


def _best_label(record: BreastRecord, prefer: str) -> Adenopathy:
    """Pick the adenopathy label for a breast from its two candidate sources.

    Histology is ground truth and wins whenever it resolved. Imaging is the radiologist's
    impression; it roughly doubles the usable cohort but is a weaker target, so it is only consulted
    when histology is silent -- and the chosen source travels with the label so the two tracks can
    always be reported separately.
    """
    from_hist = _extract(record, "biopsy", labels.from_histology)
    if from_hist.is_known and prefer in (SOURCE_HISTOLOGY, "both"):
        return from_hist

    if prefer in (SOURCE_IMAGING, "both"):
        from_img = _extract(record, "ultrasound", labels.from_imaging)
        if from_img.is_known:
            return from_img

    return from_hist if from_hist.source != UNKNOWN else Adenopathy()


def load(
    path: Path | None = None, prefer: str = SOURCE_HISTOLOGY
) -> tuple[list[BreastRecord], LoadReport]:
    """Read the metadata sheet and build one record per breast.

    ``prefer`` selects the label track: :data:`~src.schema.SOURCE_HISTOLOGY` for biopsy-confirmed
    labels only, :data:`~src.schema.SOURCE_IMAGING` for ultrasound impressions only, or ``"both"``
    to fall back from histology to imaging. The histology track is the default because it is the
    one the clinical question actually asks about.
    """
    path = path or default_path()
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))

    data = [r for r in rows[3:] if r and _CODE.match(_cell(r, COL_CODE))]

    grouped: dict[str, list[list[str]]] = defaultdict(list)
    for row in data:
        grouped[_cell(row, COL_CODE)].append(row)

    identical = sum(
        1
        for group in grouped.values()
        if len(group) > 1 and all(tuple(r) == tuple(group[0]) for r in group)
    )

    records = []
    for code, group in sorted(grouped.items()):
        patient, session, _class_token, side = parse_code(code)
        row = group[0]
        # Build the record first: the label extractors need its side-segmented text.
        record = BreastRecord(
            collection=COLLECTION,
            local_patient_id=patient,
            session=session,
            side=side,
            code=code,
            classification=_cell(row, COL_CLASSIFICATION),
            reports=Reports(
                mammography=_cell(row, COL_MAMMOGRAPHY),
                ultrasound=_cell(row, COL_ULTRASOUND),
                biopsy=_cell(row, COL_BIOPSY),
            ),
            age=_integer(_cell(row, COL_AGE)),
            birads=_cell(row, COL_BIRADS),
            composition=_cell(row, COL_COMPOSITION),
            lesion_rows=len(group),
        )
        records.append(_with_label(record, _best_label(record, prefer)))

    report = LoadReport(
        rows=len(data),
        breasts=len(records),
        patients=len({r.patient_id for r in records}),
        duplicate_codes=sum(1 for g in grouped.values() if len(g) > 1),
        identical_duplicates=identical,
        classification=dict(Counter(r.classification for r in records)),
        histology=dict(
            Counter(labels.from_histology(r.text_for_side("biopsy")).value for r in records)
        ),
        imaging=dict(
            Counter(labels.from_imaging(r.text_for_side("ultrasound")).value for r in records)
        ),
    )
    return records, report


def _with_label(record: BreastRecord, adenopathy: Adenopathy) -> BreastRecord:
    """A copy of ``record`` carrying ``adenopathy``.

    :class:`~src.schema.BreastRecord` is frozen and caches its segmentation, so the label is
    attached by rebuilding rather than mutating.
    """
    return BreastRecord(
        collection=record.collection,
        local_patient_id=record.local_patient_id,
        session=record.session,
        side=record.side,
        code=record.code,
        classification=record.classification,
        adenopathy=adenopathy,
        reports=record.reports,
        age=record.age,
        birads=record.birads,
        composition=record.composition,
        mass_present=record.mass_present,
        lesion_rows=record.lesion_rows,
    )

"""Assembling a modelling cohort from the two collections.

A *cohort* here is a list of :class:`~src.schema.BreastRecord` plus an explicit statement of which
breasts were admitted and why. Three filters shape it, and all three are consequences of findings
documented in ``documentation/adenopathy-research.md``:

**Malignant only, by default.** The clinical question -- does this patient have axillary adenopathy
at the time of surgery -- only arises once a tumour has been found. On a mixed cohort the task
degenerates: adenopathy correlates with malignancy, so a model can score well by detecting cancer
instead of nodal involvement, and that failure is invisible in the metrics. The all-breasts run is
kept as an ablation precisely to measure that gap.

**A mass must have been present.** In RDBMC the associated-features field is blank for every breast
without a mass, so absence of the adenopathy flag there means *not assessed*. Admitting those as
negatives would invent roughly 200 fabricated negatives.

**Labels carry their provenance.** Dense labels are curated structured fields; adipose labels are
mined from narrative text. They are not interchangeable evidence, so
:attr:`~src.schema.Adenopathy.source` travels with every record and the summary breaks the cohort
down by it. A pooled result that holds only on one collection is a finding, not a nuisance.
"""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src import rabmc, rdbmc
from src.schema import MALIGNANT, NEGATIVE, POSITIVE, SOURCE_HISTOLOGY, BreastRecord


@dataclass(frozen=True)
class Cohort:
    """A modelling cohort and the accounting that produced it."""

    records: list[BreastRecord]
    excluded: dict[str, int]
    label_track: str

    def __len__(self) -> int:
        return len(self.records)

    @property
    def patients(self) -> set[str]:
        return {r.patient_id for r in self.records}

    @property
    def targets(self) -> list[int]:
        return [r.adenopathy.target for r in self.records]

    @property
    def groups(self) -> list[str]:
        """The grouping key for cross-validation: the namespaced patient id, never the bare one."""
        return [r.patient_id for r in self.records]

    @property
    def prevalence(self) -> float:
        return sum(self.targets) / len(self.records) if self.records else 0.0

    def summary(self) -> str:
        by_collection = Counter(r.collection for r in self.records)
        by_source = Counter(r.adenopathy.source for r in self.records)
        positives = Counter(r.collection for r in self.records if r.adenopathy.target == 1)
        unlateralised = sum(1 for r in self.records if not r.adenopathy.lateralised)
        mixed = sum(
            1
            for patient in self.patients
            if len({r.adenopathy.value for r in self.records if r.patient_id == patient}) > 1
        )
        lines = [
            (
                f"cohort: {len(self.records)} breasts over {len(self.patients)} patients "
                f"(label track: {self.label_track})"
            ),
            (
                f"  positive {sum(self.targets)} / negative "
                f"{len(self.records) - sum(self.targets)} -> prevalence {self.prevalence:.1%}"
            ),
            f"  by collection:   {dict(by_collection)}",
            f"  positives:       {dict(positives)}",
            f"  label source:    {dict(by_source)}",
            f"  label resting on bilateral text: {unlateralised}",
            f"  patients whose two breasts disagree on the label: {mixed}",
            f"  excluded:        {self.excluded}",
        ]
        return "\n".join(lines)


def build(
    label_track: str = SOURCE_HISTOLOGY,
    malignant_only: bool = True,
    require_mass: bool = True,
    collections: tuple[str, ...] = ("dense", "adipose"),
    dense_path: Path | None = None,
    adipose_path: Path | None = None,
) -> Cohort:
    """Assemble a cohort.

    ``label_track`` is passed to the adipose loader -- ``"histology"`` for biopsy-confirmed labels,
    ``"imaging"`` for ultrasound impressions, ``"both"`` to fall back. It has no effect on the dense
    collection, whose label is a curated field either way.
    """
    records: list[BreastRecord] = []
    if "dense" in collections:
        dense, _ = rdbmc.load(dense_path)
        records += dense
    if "adipose" in collections:
        adipose, _ = rabmc.load(adipose_path, prefer=label_track)
        records += adipose

    excluded: Counter[str] = Counter()
    kept = []
    for record in records:
        if malignant_only and record.classification != MALIGNANT:
            excluded["not malignant"] += 1
            continue
        if not record.adenopathy.is_known:
            excluded["adenopathy not assessed"] += 1
            continue
        # Only the dense collection reports mass presence; the adipose sheet has no such field, so
        # this filter cannot be applied there and the records pass through.
        if require_mass and record.mass_present is False:
            excluded["no mass present"] += 1
            continue
        kept.append(record)

    # Guard the invariant that makes grouping meaningful. Both collections number patients from
    # 0001 and 203 ids collide, so a bare 4-digit key would silently merge strangers.
    assert all("-" in r.patient_id for r in kept), "patient ids must be collection-namespaced"

    return Cohort(records=kept, excluded=dict(excluded), label_track=label_track)


def label_distribution(records: list[BreastRecord]) -> dict[str, int]:
    """Counts of each adenopathy value, for reporting rather than modelling."""
    return dict(Counter(r.adenopathy.value for r in records))


def positives(records: list[BreastRecord]) -> list[BreastRecord]:
    return [r for r in records if r.adenopathy.value == POSITIVE]


def negatives(records: list[BreastRecord]) -> list[BreastRecord]:
    return [r for r in records if r.adenopathy.value == NEGATIVE]

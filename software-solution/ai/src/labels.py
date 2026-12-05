"""Mining the axillary-adenopathy label out of Romanian report text.

The adipose collection has no structured lesion fields, so its label has to be read from the
narrative. Three traps make a keyword search actively wrong here, and each is handled explicitly.

**The lymphovascular-invasion decoy.** The single most common nodal-sounding sentence in these
reports is::

    Nu sunt prezente semne histologice de invazie tumorala venoasa, limfatica sau perineurala

That is *lymphovascular invasion* -- tumour cells inside lymphatic capillaries at the tumour margin
-- and it is a property of the primary tumour, not of the axillary nodes. It contains ``limfatica``
and nothing else nodal. Matching on ``limfatic`` alone labels a large share of the cohort from a
sentence about something else, so :data:`_LVI` is subtracted before anything is read.

**Negation.** ``fara adenopatii axilare`` and ``adenopatie axilara prezenta`` share every keyword
and carry opposite labels. A keyword matcher inverts the label on roughly half the mentions. The
negation cues here are a compact, Romanian-specific ConText trigger set (:data:`_NEGATION`) applied
within the sentence.

**Laterality.** The axilla is ipsilateral to its breast, and the reports are patient-level, so a
nodal statement about the left axilla says nothing about the right breast. Everything in this module
operates on text already restricted to one side by :mod:`src.reports`.

Two label sources are produced, deliberately kept separate rather than merged:

:data:`~src.schema.SOURCE_HISTOLOGY`
    An ipsilateral nodal *specimen* was taken and read. This is ground truth, and it is what the
    clinical question means by adenopathy at the time of surgery.

:data:`~src.schema.SOURCE_IMAGING`
    The ultrasound describes the ipsilateral axilla. This is the radiologist's impression, not
    histology -- the same weakness Abel et al. 2022 acknowledge. It roughly doubles the usable
    cohort, so it is offered as a separate, clearly-labelled track.
"""

import re

from src.reports import normalise
from src.schema import (
    NEGATIVE,
    POSITIVE,
    SOURCE_HISTOLOGY,
    SOURCE_IMAGING,
    UNKNOWN,
    Adenopathy,
)

# --------------------------------------------------------------------------------------------
# Sentence handling
# --------------------------------------------------------------------------------------------

# Full stops, semicolons and newlines end a sentence. A colon does **not**: Romanian reports use it
# to separate a specimen header from its body ("2.Adenopatie axilara dr: Materialul examinat ..."),
# so splitting on it severs every finding from the specimen it belongs to.
_SENTENCE = re.compile(r"(?<=[.;])\s+|\n+")

#: Romanian negation and normality cues. Scoped to the sentence, ConText-style.
_NEGATION = re.compile(
    r"\bfara\b|\bnu\s+(?:sunt|se|s-au|este|a\s+fost)\b|\bnu\s+prezinta\b|"
    r"\babsent\w*\b|\blipsa\b|\blibere?\s+de\b|\bin\s+limite\s+normale\b|"
    r"\baspect\s+normal\b|\bnemodificat\w*\b|\bnesemnificativ\w*\b"
)

#: Lymphovascular invasion -- about the tumour margin, not the nodes. Subtracted before matching.
_LVI = re.compile(
    r"invazie\s+(?:tumorala\s+)?(?:venoasa|perineurala|vasculara)?[\s,]*"
    r"(?:sau\s+)?(?:angio-?\s?)?limfatic\w*|"
    r"emboli\s+angio-?\s?limfatic\w*|"
    r"invazie\s+limfo-?vasculara|\blvi\b"
)

# --------------------------------------------------------------------------------------------
# Histology: was an ipsilateral nodal specimen taken, and what did it show?
# --------------------------------------------------------------------------------------------

#: A nodal specimen header or an explicitly examined node.
_NODAL_SPECIMEN = re.compile(
    r"(?:punctie\s+)?biopsie\s+axilara|adenopatie\s+axilara|biopsie\s+ganglion\w*|"
    r"punctie\s+axilara|ganglion\w*\s+axilar\w*|ganglion\w*\s+sentinel\w*|"
    r"biopunctat\s+limfoganglionar|parenchim\s+limfoganglionar|punctie\s+biopsie\s+limfoganglionara"
)

#: Metastatic involvement of a node. The phrasings here were collected by auditing every extracted
#: label against its source sentence; the sheet uses ``ganglionare``, ``tumorala`` and
#: ``limfoganglionara`` interchangeably, and contains the typo ``metstaze``.
_NODAL_POSITIVE = re.compile(
    r"metastaz\w*\s+(?:limfo)?ganglionar\w*|metastaz\w*\s+tumoral\w*|"
    r"(?:limfo)?ganglionar\w*\s+metastat\w*|limfoganglion\w*\s+cu\s+metastaz\w*|"
    r"adenopatie\s+metastatic\w*|adenopatie[^.;]{0,30}aspect\s+malign|"
    r"determinare\s+secundara\s+(?:limfo)?ganglionar\w*|metastaz\w*\s+de\s+carcinom|"
    r"metst?az\w*\s+(?:limfo)?ganglionar\w*|"
    r"infiltrat\w*\s+(?:de\s+)?carcinom|infiltrat\s+tumoral|"
    r"infiltrate?\s+(?:in\s+proportie[^.;]{0,30})?\s*de\s+o\s+proliferare\s+"
    r"(?:tumorala|neoplazica)(?:\s+malign\w*|\s+de\s+tipul)|"
    r"proliferare\s+tumorala\s+malign\w*|contin[^.;]{0,30}metastaz\w*"
)

#: Nodal tissue itself. A positive finding must be stated in a sentence that names nodal tissue,
#: not merely sit inside a nodal specimen section. Section tracking alone let breast-lesion
#: sentences ("fragmentele biopsice examinate prezinta un infiltrat tumoral in proportie de 60%")
#: be read as nodal metastasis whenever a nodal header had opened earlier in the report.
_NODAL_TISSUE = re.compile(
    r"limfoganglion\w*|ganglion\w*|adenopat\w*|nodul\w*\s+limfatic\w*|"
    r"tesut\s+limfoid|parenchim\s+limfoid"
)

#: Intramammary and intramuscular nodes are not axillary. The clinical question is specifically
#: about the axillary basin, so these sections are reported as unassessed rather than merged in.
_NON_AXILLARY_NODE = re.compile(r"intramamar\w*|intramuscular\w*|supraclavicular\w*|mamar\w*\s+intern")

#: ConText's uncertainty axis. ``se efectueaza studii imunohistochimice pentru excluderea unor
#: eventuale metastaze limfoganglionare`` means the opposite of a positive: tests are pending *to
#: rule out* nodal spread. Without this, patient 0224's healthy breast was labelled positive.
_HEDGE = re.compile(
    r"pentru\s+excluderea|in\s+vederea\s+exclud\w*|eventual\w*|posibil\w*|probabil\w*|"
    r"se\s+efectueaza\s+in\s+continuare|urmeaza\s+a\s+fi|se\s+recomanda|"
    r"in\s+curs\s+de|nu\s+se\s+poate\s+exclude|suspiciune\s+de|a\s+se\s+corela"
)

#: A node examined and found clear.
_NODAL_NEGATIVE = re.compile(
    r"libere?\s+de\s+malignitate|fara\s+semne\s+histologice\s+de\s+malignitate|"
    r"fara\s+(?:semne|imagini|celule)\s+de\s+malignitate|"
    r"histiocitoza\s+sinusal\w*|hiperplazie\s+limfoid\w*|limfadenita\s+reactiv\w*|"
    r"fara\s+metastaz\w*|nu\s+se\s+(?:identifica|evidentiaza)[^.;]{0,40}metastaz\w*|"
    r"aspect\s+reactiv|modificari\s+reactive"
)

# --------------------------------------------------------------------------------------------
# Imaging: what does the ultrasound say about the ipsilateral axilla?
# --------------------------------------------------------------------------------------------

#: An axillary nodal finding that counts as suspicious on ultrasound.
_ECHO_SUSPICIOUS = re.compile(
    r"ganglion\w*\s+suspect\w*|adenopat\w*|ganglion\w*\s+(?:mari\w*|rotund\w*|globulos\w*)|"
    r"corticala\s+(?:de\s+|mai\s+|groasa|ingrosat\w*|neregulat\w*)|"
    r"hil\w*\s+(?:sters|absent|excentric|deplasat|efasat)|fara\s+hil|"
    r"ganglion\w*\s+(?:hipoecogen\w*|inomogen\w*)"
)

#: An axilla described as normal.
_ECHO_NORMAL = re.compile(
    r"ganglioni?\s+cu\s+aspect\s+normal|ganglioni?\s+(?:de\s+)?aspect\s+normal|"
    r"fara\s+adenopat\w*|absenta\s+adenopat\w*|fara\s+ganglion\w*|"
    r"axila\s+(?:libera|normala)|ganglioni?\s+nemodificati|"
    r"fara\s+(?:elemente|formatiuni)\s+patologice"
)

#: Cortical thickness, the single most informative measurement in an axillary ultrasound report.
_CORTEX = re.compile(r"corticala[^.;]{0,60}?(\d+(?:[.,]\d+)?)\s*mm")

#: Literature suspicion threshold for nodal cortical thickness, in millimetres.
CORTEX_SUSPICIOUS_MM = 3.0


def _sentences(text: str) -> list[str]:
    """Normalised sentences with the lymphovascular-invasion clauses blanked out."""
    flat = normalise(text)
    return [_LVI.sub(" ", s).strip() for s in _SENTENCE.split(flat) if s.strip()]


def _negated(sentence: str, finding_at: int) -> bool:
    """Whether a negation cue governs a finding at ``finding_at`` in ``sentence``.

    Romanian puts its negation before the finding (``fara adenopatii``, ``nu se evidentiaza
    ganglioni``), so only cues to the left of the match scope over it. A cue appearing *after* the
    finding usually belongs to a following clause -- ``ganglion suspect [...], fara efractie
    capsulara`` is positive, not negative.
    """
    return any(cue.end() <= finding_at for cue in _NEGATION.finditer(sentence))


def cortical_thickness_mm(text: str) -> float | None:
    """The largest reported nodal cortical thickness in millimetres, if the text states one.

    A cortex above :data:`CORTEX_SUSPICIOUS_MM` is the canonical marker of nodal involvement: a
    metastatic deposit seeds the subcapsular sinus, which sits in the cortex, so the cortex thickens
    before the node changes shape. That also makes this number a near-perfect label, which is why it
    is read here for *labelling* and removed by :func:`scrub_nodal` before text becomes a feature.
    """
    values = [
        float(match.group(1).replace(",", "."))
        for sentence in _sentences(text)
        for match in _CORTEX.finditer(sentence)
    ]
    return max(values) if values else None


#: A *breast* specimen header. Closes a nodal section -- the report has moved on to other tissue.
#: The lesion-flavoured variants ("leziune tumorala CSI san stang", "formatiune hipoecogena CSE")
#: were added after the audit: without them a nodal section stayed open across the whole report.
_BREAST_SPECIMEN = re.compile(
    r"biopsie\s+mamara|punctie\s+mamara|parenchim\s+mamar|biopunctat\s+mamar|"
    r"piesa\s+de\s+sectoriectomie|sectoriectomie|mastectomie|tumorectomie|"
    r"biopsie\s+(?:incizionala|excizionala)|biopsie\s+asistata\s+de\s+vacuum|\bvab\b|"
    r"leziune\s+(?:tumorala|birads|hipoecogena)|formatiune\s+(?:tumorala|hipoecogena|nodulara)|"
    r"punctie\s+biopsie\s+formatiune|opacitate|microcalcificari|arie\s+de\s+distorsiune"
)


def from_histology(side_text: str) -> Adenopathy:
    """Read the nodal label from the ipsilateral portion of a biopsy report.

    These reports are **numbered specimen sections**, not free prose::

        MACRO: 1. Punctie biopsie mamara stg CSI-CSE: Doua fragmente [...]
               2. Punctie biopsie axilara stg: Trei fragmente [...]
        MICRO: 1. Punctie biopsie mamara stg: [...] carcinom mamar invaziv NST [...]
               2. Punctie biopsie axilara stg: [...] libere de malignitate [...]

    A finding therefore belongs to whichever specimen header most recently opened, and the header
    usually sits in a different sentence from the finding. So the section is *tracked*: a nodal
    header opens nodal context, a breast header closes it, and only findings inside nodal context
    are read. Without that, ``proliferare tumorala maligna`` describing the primary tumour would be
    read as nodal metastasis in nearly every malignant case.

    ``side_text`` must already be restricted to one side. Returns :data:`~src.schema.UNKNOWN` when
    no nodal specimen was taken -- the common case, and emphatically *not* a negative: most patients
    never had their axilla sampled at all.
    """
    specimen_seen = False
    in_nodal_section = False
    non_axillary_only = True
    positive_evidence = negative_evidence = ""

    for sentence in _sentences(side_text):
        names_tissue = bool(_NODAL_TISSUE.search(sentence))
        opens_nodal = bool(_NODAL_SPECIMEN.search(sentence))
        opens_breast = bool(_BREAST_SPECIMEN.search(sentence))

        if opens_nodal or names_tissue:
            # A sentence that names nodal tissue is about the node, whether or not a specimen
            # header preceded it. Some reports put the header in MACRO and the finding in MICRO
            # with only "...de limfoganglion si de tesut conjunctivo-adipos infiltrate de o
            # proliferare tumorala..." to identify it, after an intervening breast specimen.
            specimen_seen = True
            in_nodal_section = True
            if not _NON_AXILLARY_NODE.search(sentence):
                non_axillary_only = False
        elif opens_breast:
            # A breast header closes nodal context -- unless the same sentence also names nodal
            # tissue, because a nodal deposit is sometimes reported in the breast specimen's
            # conclusion ("...san drept, cadran supero-extern cu determinare secundara
            # limfoganglionara axilara drept").
            in_nodal_section = False

        if not in_nodal_section:
            continue

        if _HEDGE.search(sentence):
            # Pending or rule-out wording states no finding either way.
            continue

        hit = _NODAL_POSITIVE.search(sentence)
        if hit and names_tissue and not _negated(sentence, hit.start()):
            positive_evidence = positive_evidence or sentence
        if _NODAL_NEGATIVE.search(sentence):
            negative_evidence = negative_evidence or sentence

    if not specimen_seen:
        return Adenopathy(UNKNOWN, SOURCE_HISTOLOGY, "no ipsilateral nodal specimen in the report")

    if non_axillary_only:
        return Adenopathy(
            UNKNOWN, SOURCE_HISTOLOGY, "only a non-axillary node (intramammary/other) was sampled"
        )

    # An explicit statement of malignancy in the node outranks a reactive description elsewhere in
    # the same specimen: a partially involved node still reports sinus histiocytosis in the
    # uninvolved part.
    if positive_evidence:
        return Adenopathy(POSITIVE, SOURCE_HISTOLOGY, positive_evidence[:300])
    if negative_evidence:
        return Adenopathy(NEGATIVE, SOURCE_HISTOLOGY, negative_evidence[:300])
    return Adenopathy(UNKNOWN, SOURCE_HISTOLOGY, "nodal specimen taken, outcome not parsed")


def from_imaging(side_text: str) -> Adenopathy:
    """Read the nodal label from the ipsilateral portion of an ultrasound report.

    This is the radiologist's impression rather than histology. A cortical thickness above
    :data:`CORTEX_SUSPICIOUS_MM` counts as suspicious on its own, since the measurement is more
    specific than the surrounding prose.
    """
    cortex = cortical_thickness_mm(side_text)
    if cortex is not None and cortex >= CORTEX_SUSPICIOUS_MM:
        return Adenopathy(POSITIVE, SOURCE_IMAGING, f"nodal cortex {cortex:g} mm")

    suspicious = normal = ""
    for sentence in _sentences(side_text):
        hit = _ECHO_SUSPICIOUS.search(sentence)
        if hit and not _negated(sentence, hit.start()):
            suspicious = suspicious or sentence
        if _ECHO_NORMAL.search(sentence):
            normal = normal or sentence

    if suspicious:
        return Adenopathy(POSITIVE, SOURCE_IMAGING, suspicious[:300])
    if normal:
        return Adenopathy(NEGATIVE, SOURCE_IMAGING, normal[:300])
    return Adenopathy(UNKNOWN, SOURCE_IMAGING, "axilla not described on this side")


# --------------------------------------------------------------------------------------------
# Scrubbing: the same vocabulary, removed from anything used as input
# --------------------------------------------------------------------------------------------

#: Any nodal mention. Used to delete sentences from feature text, not to label.
_NODAL_ANY = re.compile(
    r"ganglion\w*|limfoganglion\w*|adenopat\w*|axilar\w*|\baxila\b|corticala|"
    r"nodul\w*\s+limfatic\w*|sentinel\w*|\bhil\w*\b"
)

REDACTION = "[nodal statement removed]"


def mentions_nodal(fragment: str) -> bool:
    """Whether a fragment of report text speaks about the axilla or a lymph node.

    The predicate :func:`scrub_nodal` applies to whole sentences, exposed so that a caller working
    at a finer grain uses the *same* vocabulary rather than writing a second one that drifts from
    it. Lymphovascular invasion is removed before the test for the reason given in
    :func:`scrub_nodal`: it describes the primary tumour and is a legitimate predictor.

    :mod:`src.size_baseline` needs the finer grain. A Romanian report routinely puts the mass and
    the axilla in one sentence, so deleting the sentence deletes the tumour's size along with the
    nodal statement, and it deletes it precisely for the breasts that have adenopathy.
    """
    return bool(_NODAL_ANY.search(_LVI.sub(" ", normalise(fragment))))


def scrub_nodal(text: str, marker: str = REDACTION) -> str:
    """Remove every sentence that mentions the axilla or a lymph node.

    The label lives in these sentences, so they cannot be model input: the clinical brief forbids
    using the nodal metastasis finding, and the ultrasound's cortical measurement is close to a
    direct statement of the answer. Lymphovascular-invasion clauses are *kept*, since they describe
    the primary tumour and are a legitimate predictor.

    Sentences are replaced by ``marker`` rather than deleted, so the before/after AUC comparison is
    not confounded by a change in document length.
    """
    out = []
    for sentence in _SENTENCE.split(text):
        if not sentence.strip():
            continue
        probe = _LVI.sub(" ", normalise(sentence))
        out.append(marker if _NODAL_ANY.search(probe) else sentence.strip())
    return " ".join(out).strip()

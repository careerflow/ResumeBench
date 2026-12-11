"""ResumeBench scoring algorithm.

Per-field scoring with direct identity-field matching for structured resume
extraction.

1. **Per-field units.**  Each field in a matched entity is scored
   independently — partial credit for records that match some fields but
   not all.
2. **Identity matching.**  Entities in structured sections (experience,
   education, projects, etc.) are matched by identity fields (company,
   institution + studyType + years, …): among pairs
   that pass a configurable gate (default 1.0 = all identity fields must
   match), an optimal one-to-one (Hungarian) assignment, so list order does
   not count.  Keyword sections (languages, interests, profiles,
   publications) use Hungarian alignment on mismatched cells.
3. **Empty is not free.**  Basics fields count only where the label or the
   parser has a value.  Skills: one unit per skill.
4. **Section-averaged and pooled.**  Per document, F1 / precision / recall are
   computed per section (sections present in the label or the output) and
   averaged, so every section weighs the same; a section only one side has
   scores 0.  ``micro_*`` pools all units of the document instead.
5. **Exact text.**  Strings match ignoring only letter case (Unicode case folding),
   whitespace (all of it, so line wraps do not count) and decorative icons —
   punctuation and spelling count.
   Bullet lines are compared as a multiset (their order does not count).
   Typographic variants of one character are folded (hyphens/dashes → "-",
   apostrophes → "'", double quotes → '"', soft hyphens read as "-" (in these PDFs they occur only at a line end, where the page prints a hyphen), ligatures
   expanded); bullet glyphs are not dashes.  Booleans match only
   booleans, numbers only numbers, a numeric string read as its number ("2020" equals 2020).  A malformed output (not an object) or item scores as empty /
   spurious instead of raising.
6. **Boolean null ≡ false.**  For boolean flags (``hasPersonalPhoto``,
   ``currentlyWorkHere``, ``inProgress``, etc.), ``null`` (not stated) is
   treated as ``false`` on either side.  ``references.status`` is three-valued
   (true: a referee is printed; false: "available on request"; null: not
   mentioned) and is compared as written.
   Identity years (``startYear``, ``endYear``) printed on one side only do not
   block a pairing; they are scored as ordinary fields.
7. **Nested entries.**  Inside a matched experience entry, its ``positions[]``
   (title, dates, current flag, role description) are aligned one-to-one and
   scored field by field; inside a matched custom section, its ``items[]``
   (subHeader, summary, dates, bullets) are scored the same way.  Description
   groups (``{sectionTitle, items}``) are scored by their lines; group titles
   and section titles are not scored, except ``customSections.sectionTitle``,
   which identifies a custom section and must match.
8. **Basics name.**  ``fullName``, ``prefix`` and ``suffix`` are scored (the
   ``basics`` key fields in ``sections.py``); ``fname`` and ``lname`` are in the
   schema but not scored.

"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from resume_bench.schema.sections import SectionKind, SectionSpec

__all__ = [
    "CONTACT_FIELDS",
    "DEFAULT_GATE",
    "IDENTITY_FIELDS",
    "KEYWORD_SECTIONS",
    "LOCATION_FIELDS",
    "NESTED_FIELDS",
    "SECTION_SCHEMA_FIELDS",
    "normalize",
    "score_resume_strict",
]

# ---------------------------------------------------------------------------
# Schema field definitions
# ---------------------------------------------------------------------------

SECTION_SCHEMA_FIELDS: dict[str, list[str]] = {
    "experience": [
        "company",
        "companyDescription",
        "city",
        "state",
        "country",
        "isRemote",
        "companyUrl",
    ],
    "education": [
        "institution",
        "area",
        "studyType",
        "score",
        "startMonth",
        "startYear",
        "endMonth",
        "endYear",
        "currentlyStudyHere",
        "city",
        "state",
        "country",
    ],
    "projects": [
        "name",
        "startYear",
        "endYear",
        "url",
        "companyName",
        "city",
        "state",
        "country",
        "startMonth",
        "endMonth",
        "inProgress",
    ],
    "certifications": ["name", "issuer", "date", "summary", "url"],
    "awards": ["title", "awarder", "date", "summary", "url"],
    "volunteering": [
        "organization",
        "position",
        "startYear",
        "endYear",
        "currentlyVolunteerHere",
        "startMonth",
        "endMonth",
        "city",
        "state",
        "country",
        "summary",
    ],
    "publications": ["name", "publisher", "date", "summary"],
    "languages": ["name", "level"],
    "interests": ["name"],
    "profiles": ["network", "url"],
    "customSections": ["sectionTitle", "summary"],
    "personalSummary": ["text"],
}

# Lists nested inside an entity, scored inside a matched pair: section -> (list field, scored fields of one entry)
NESTED_FIELDS: dict[str, tuple[str, list[str]]] = {
    "experience": (
        "positions",
        ["title", "startMonth", "startYear", "endMonth", "endYear", "currentlyWorkHere", "roleDescription"],
    ),
    "customSections": (
        "items",
        ["subHeader", "summary", "startMonth", "startYear", "endMonth", "endYear", "inProgress"],
    ),
}

# ---------------------------------------------------------------------------
# Identity matching constants
# ---------------------------------------------------------------------------

DEFAULT_GATE = 1.0

CONTACT_FIELDS = {"email", "phone", "linkedinUrl"}
LOCATION_FIELDS = {"city", "state", "country"}

IDENTITY_FIELDS: dict[str, set[str]] = {
    "experience": {"company"},
    "education": {"institution", "studyType", "startYear", "endYear"},
    "projects": {"name", "startYear", "endYear"},
    "certifications": {"name", "issuer"},
    "awards": {"title"},
    "volunteering": {"organization", "position", "startYear", "endYear"},
    "customSections": {"sectionTitle"},
    "publications": {"name"},
    "languages": {"name"},
    "interests": {"name"},
    "profiles": {"network"},
}

KEYWORD_SECTIONS = {"languages", "interests", "profiles", "publications"}

_NAME_PARTS = ("prefix", "fname", "lname", "suffix")

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _is_empty(val) -> bool:
    if val is None:
        return True
    if isinstance(val, str) and not val.translate(_INVISIBLE).strip():
        return True
    if isinstance(val, list) and not val:
        return True
    return bool(isinstance(val, dict) and all(_is_empty(v) for v in val.values()))


def _unwrap_items(section_data):
    """Extract the items list from a possibly-wrapped section.

    - list → return as-is (already a list of entities)
    - dict with "items" key → return items list (standard wrapper)
    - dict without "items" → return [dict] (singleton like personalSummary)
    - anything else → return []
    """
    if isinstance(section_data, list):
        return section_data
    if isinstance(section_data, dict):
        if "items" not in section_data:
            return [section_data]
        items = section_data["items"]
        if items is None or items is False or _is_empty(items):  # null, "", false: an empty placeholder
            return []
        if isinstance(items, list):
            return items
        return [items]  # one object written without its list, or one malformed value (one bad unit)
    if section_data is False or _is_empty(section_data):
        return []
    return [section_data]  # a malformed section value with content: one bad unit


_SKILL_SEP = re.compile(
    r"[,;|\u2502\u2503\uff5c\u2223\u2022\u25aa\u25cf\u30fb\u2219\u25e6\uff0c\u3001\u060c\u25a0\u25c6\u2023\u2043\u25cb\u22c5\u2981\u2027\uf0b7]|\s\u00b7|\u00b7\s"
)  # middot only when spaced ("Intel·ligència" stays)


_INVISIBLE = dict.fromkeys(
    map(
        ord,
        "\u200b\u200c\u200d\u2060\u2061\u2062\u2063\u2064\ufeff\u00ad"
        "\u200e\u200f\u061c\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"  # direction marks
        "\u3164\u2800",  # blank-looking fillers (Hangul filler, braille blank)
    )
)


_PUA = re.compile(
    "^\\s*[\ue000-\uf8ff][\ue000-\uf8ff\\s]*$"
)  # a value made only of private-use glyphs is garbled text, not empty


def _text_blank(x: object) -> bool:
    """One emptiness test for a line of text (bullet, skill): null, false, or empty after invisible characters."""
    if isinstance(x, (dict, list)):
        return _blank(x)
    return (
        x is None
        or x is False
        or (not _ICONS.sub("", str(x).translate(_INVISIBLE)).strip() and not _PUA.search(str(x)))
    )


def _blank(x: object) -> bool:
    """A blank placeholder item: null, false, an empty or invisible-only string, a list of blanks, or an object
    with no text or number in it (only empty values and flags: a stub such as {"currentlyWorkHere": false})."""
    if x is None or x is False:
        return True
    if isinstance(x, str):
        return not x.translate(_INVISIBLE).strip()
    if isinstance(x, list):
        return all(_blank(y) for y in x)
    if isinstance(x, dict):  # no text or number: only empty values and boolean flags
        return all(isinstance(v, bool) or (v != 0 and _blank(v)) for v in x.values())
    return False


def _skill_list(category: object) -> list:
    """The skills of one category; a single string is one entry (split at separators later), not characters."""
    if not isinstance(category, dict):
        return []
    s = category.get("skills")
    if isinstance(s, str):
        return [s]
    return s if isinstance(s, list) else []


def _drop_lead_and(items: list, label_keys: set) -> list:
    """', and' is a comma: an output item that starts with 'and ' (a list the parser already split at its commas)
    loses that word when the label holds the bare item and not the item with 'and'."""
    out = []
    for s in items:
        if isinstance(s, str) and re.match(r"\s*and\s+", s, flags=re.I):
            bare = re.sub(r"^\s*and\s+", "", s, flags=re.I)
            if _key(bare) in label_keys and _key(s) not in label_keys:
                s = bare
        out.append(s)
    return out


def _split_named_items(items: list[dict]) -> list[dict]:
    """Interests split exactly like skills: one item per separated part of its name (other fields copied)."""
    out: list[dict] = []
    for x in items:
        n = x.get("name")
        if isinstance(n, str) and _SKILL_SEP.search(n):
            out.extend({**x, "name": part} for part in _split_comma_skills([n]))
        else:
            out.append(x)
    return out


def _split_comma_skills(skills: list[str]) -> list[str]:
    """Split skill strings into individual skills at commas, semicolons, pipes and inline bullets."""
    result: list[str] = []
    for s in skills:
        if not isinstance(s, str):
            result.append(s)
            continue
        if _SKILL_SEP.search(s):
            parts = [x.strip() for x in _SKILL_SEP.split(s)]
            parts = [parts[0]] + [re.sub(r"^and\s+", "", x, flags=re.I) for x in parts[1:]]  # ", and" is a comma
            result.extend(x for x in parts if x)
        else:
            result.append(s)
    return result


# ---------------------------------------------------------------------------
# Hungarian entity alignment (cell-mismatch cost, rejects total mismatches)
# ---------------------------------------------------------------------------


def _rb_cell_mismatch_count(
    gt_ent: dict,
    pred_ent: dict,
    s_fields: Sequence[str],
) -> tuple[int, int]:
    """Count mismatched cells between two entities (for Hungarian cost matrix)."""
    mismatches = 0
    total = 0

    for field in s_fields:
        gt_v = gt_ent.get(field)
        pred_v = pred_ent.get(field)
        gt_e = _is_empty(gt_v)
        pred_e = _is_empty(pred_v)
        total += 1

        if gt_e and pred_e:
            continue
        elif gt_e or pred_e:
            mismatches += 1
        elif isinstance(gt_v, bool) or isinstance(pred_v, bool) or isinstance(gt_v, dict):
            if not _field_passes(field, gt_v, pred_v):
                mismatches += 1
        elif isinstance(gt_v, (int, float)):
            if gt_v != pred_v:
                mismatches += 1
        elif isinstance(gt_v, str) and _key(gt_v) != _key(str(pred_v or "")):
            mismatches += 1

    gb, pb = _bullets(gt_ent), _bullets(pred_ent)
    n = max(len(gb), len(pb))
    total += n
    mismatches += n - _bullet_matches(gb, pb)

    return mismatches, total


def _rb_align_entities(
    gt_items: list[dict],
    pred_items: list[dict],
    s_fields: Sequence[str],
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Align entities with an optimal one-to-one assignment (Hungarian) that maximizes the correct units among
    pairs whose names do not differ, so list order never changes a score.

    Returns ``(matched_pairs, missed_gt_indices, spurious_pred_indices)``.
    """
    if not gt_items or not pred_items:
        return [], list(range(len(gt_items))), list(range(len(pred_items)))

    n, m = len(gt_items), len(pred_items)
    cost_matrix = np.zeros((n, m))

    id_field = s_fields[0] if s_fields else None  # keyword sections: name / network identifies the entry

    def _names_differ(g: dict, p: dict) -> bool:  # German/Fluent is not French/Fluent
        gi_, pi_ = g.get(id_field), p.get(id_field)
        return bool(id_field) and not _empty(gi_) and not _empty(pi_) and not _field_passes(id_field, gi_, pi_)

    for i, gt in enumerate(gt_items):
        for j, pred in enumerate(pred_items):
            mismatches, total = _rb_cell_mismatch_count(gt, pred, s_fields)
            if _names_differ(gt, pred) or (total > 0 and mismatches == total):
                continue  # never paired: cost 0
            c, _, _ = _score_record(gt, pred, s_fields)
            cost_matrix[i][j] = -(c + 1e-6 * (1 + total - mismatches))  # expected / predicted units do not depend on it

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    matched: list[tuple[int, int]] = []
    missed_gt = set(range(n))
    spurious_pred = set(range(m))

    for r, c in zip(row_ind, col_ind, strict=False):
        if cost_matrix[r][c] >= 0:
            continue
        matched.append((r, c))
        missed_gt.discard(r)
        spurious_pred.discard(c)

    return matched, sorted(missed_gt), sorted(spurious_pred)


# ---------------------------------------------------------------------------
# String normalization
# ---------------------------------------------------------------------------

_GLYPHS = str.maketrans(
    {
        **{c: "-" for c in "‐‑‒–—―−\uff0d\ufe58\ufe63"},  # dashes only (also fullwidth / small): bullets are not
        **{c: "'" for c in "‘’‚‛′ʼ"},
        **{c: '"' for c in "“”„‟″"},
        "\u22c6": "\u2605",  # star operator drawn as a filled rating star
        **{
            c: str(i) for i, c in enumerate("\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079")
        },  # raised digits
        **{
            c: str(i) for i, c in enumerate("\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089")
        },  # lowered digits
        **{c: "|" for c in "\u2502\u2503\uff5c\u2223"},  # box-drawing / fullwidth / divides bars look like "|"
        "­": None,
    }
)

_LIGATURES = str.maketrans(
    {"\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st"}
)


def normalize(s: object) -> str:
    """Whitespace collapsing + typographic variant folding; case and punctuation are kept."""
    if s is None:
        return ""
    t = unicodedata.normalize("NFC", str(s)).replace("\u00ad", "-")  # soft hyphens occur at line ends, printed as "-"
    t = re.sub(
        r"(?<=[^\W\d_][-\u2010\u2011\u2012\u2013\u2014\u2015\u2212])[^\S\n]*\n\s*(?=\S)|(?<=[^\W\d_][-\u2010\u2011\u2012\u2013\u2014\u2015\u2212])[^\S\n]+(?=\S)",
        "",
        t,
    )  # word-hyphen then a break or space: "Name-\nAcme" = "Name- Acme" = "Name-Acme"
    return re.sub(r"\s+", " ", t.translate(_GLYPHS).translate(_LIGATURES).translate(_INVISIBLE)).strip()


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------


# Decorative emoji in the Basic Multilingual Plane (Unicode Emoji=Yes), scored the same with or without the emoji
# selector U+FE0F. Meaningful marks are not in it and always count: (c) (r) TM !! ?!, letters (i), arrows, check
# marks, gender signs, stars, and the keycap bases # * 0-9.
_DECOR_BMP = (
    "\u231a\u231b\u2328\u23cf\u23e9-\u23f3\u23f8-\u23fa\u25aa\u25ab\u25fb-\u25fe\u2600-\u2604\u260e\u2614\u2615"
    "\u2618\u261d\u2620\u2622\u2623\u2626\u262a\u262e\u262f\u2638-\u263a\u2648-\u2653\u265f\u2660\u2663\u2665"
    "\u2666\u2668\u267b\u267e\u267f\u2692-\u2697\u2699\u269b\u269c\u26a0\u26a1\u26a7\u26aa\u26ab\u26b0\u26b1"
    "\u26bd\u26be\u26c4\u26c5\u26c8\u26ce\u26cf\u26d1\u26d3\u26d4\u26e9\u26ea\u26f0-\u26f5\u26f7-\u26fa\u26fd"
    "\u2702\u2705\u2708-\u270d\u270f\u2712\u271d\u2721\u2728\u2733\u2734\u2744\u2747\u274c\u274e"
    "\u2753-\u2755\u2757\u2763\u2764\u27b0\u27bf\u2b1b\u2b1c\u2b50\u2b55"
)
_ICONS = re.compile(
    "(?<=[\U0001f000-\U0001faff])\u200d?[\u2640\u2642\u27a1]\ufe0f?|"  # gender / direction part of a joined emoji (🏃‍♀️)
    "[\U000e0020-\U000e007f\U0001f000-\U0001f7ff\U0001f900-\U0001faff\ue000-\uf8ff\ufe0e\ufe0f\u200d\u20e3\u2706\u2709\u260f\u2302\u2316\u26b2"
    + _DECOR_BMP
    + "]"
)  # emoji (SMP pictographs and decorative BMP emoji, with or without the selector), icon-font glyphs (private use) and
#    contact pictographs: decoration. Meaningful marks (arrows, check marks, stars, (c) (r) TM) are kept.


def _key(s: object) -> str:
    """Comparison key (only letter case, whitespace, dash variants and decorative icons are ignored):
    icons removed, all whitespace removed, case folded. Spelling, punctuation and format otherwise count."""
    t = normalize(s)
    if _PUA.search(t):  # garbled private-use text is compared as it is, not reduced to an empty key
        return re.sub(r"\s+", "", t).casefold()
    return re.sub(r"\s+", "", _ICONS.sub("", t)).casefold()


def _str_match(a: object, b: object) -> float:
    """Binary string comparison after normalization, ignoring letter case."""
    return 1.0 if _key(a) == _key(b) else 0.0


def _prf(c: int, e: int, p: int) -> tuple[float, float, float]:
    # a one-sided section (only the label or only the output has units) scores 0 on the missing side
    pr = c / p if p > 0 else 0.0
    rc = c / e if e > 0 else 0.0
    return pr, rc, (2 * pr * rc / (pr + rc)) if pr + rc > 0 else 0.0


def _empty(v: object) -> bool:
    if isinstance(v, list):
        return _blank(v)
    return (
        _is_empty(v)
        if not isinstance(v, str)
        else (not _ICONS.sub("", v.translate(_INVISIBLE)).strip() and not _PUA.search(v))
    )


def _bullets(ent: dict) -> list[str]:
    """Non-empty bullet lines of an entity."""
    out: list[str] = []
    for dk in ("description", "descriptions"):
        d = ent.get(dk) or []
        if not isinstance(d, list):
            continue
        for x in d:
            if isinstance(x, dict) and "items" in x:  # a description group {sectionTitle, items}: its lines count
                lines = x.get("items")
                lines = lines if isinstance(lines, list) else [lines]
                out += [str(y).strip() for y in lines if not _text_blank(y)]
            elif not _text_blank(x):
                out.append(str(x).strip())
    return out


def _bullet_matches(gb: list[str], pb: list[str]) -> int:
    """Bullets compared as a multiset: order does not count, each line matches at most once."""
    from collections import Counter

    return sum((Counter(_key(b) for b in gb) & Counter(_key(b) for b in pb)).values())


def _coerce_int(v: object) -> object:
    """Coerce a string-encoded integer to int (e.g. '2020' -> 2020)."""
    if isinstance(v, str):
        try:
            return int(v)
        except ValueError:
            pass
    return v


def _field_passes(field: str, gv: object, pv: object) -> bool:
    """Check if a single field passes its type-appropriate matching rule."""
    if isinstance(gv, bool) or isinstance(pv, bool):
        gv = False if gv is None else gv  # null ≡ false for boolean fields (not-stated ≡ not-true)
        pv = False if pv is None else pv
        return isinstance(gv, bool) and isinstance(pv, bool) and gv == pv
    if isinstance(gv, (int, float)) or isinstance(pv, (int, float)):  # bools handled above
        gv, pv = _coerce_int(gv), _coerce_int(pv)
        return isinstance(gv, (int, float)) and isinstance(pv, (int, float)) and gv == pv
    if isinstance(gv, dict) or isinstance(pv, dict):
        if not (isinstance(gv, dict) and isinstance(pv, dict)):
            return False
        keys = set(gv) | set(pv)
        return all(_field_passes(k, gv.get(k), pv.get(k)) for k in keys)  # sub-fields by their own name (href, label)
    gs = str(gv if gv is not None else "")
    ps = str(pv if pv is not None else "")
    return _str_match(gs, ps) == 1.0


def _identity_pass_rate(
    g: dict,
    p: dict,
    section_name: str,
) -> tuple[float, int]:
    """Fraction of non-empty identity fields that match between two entities."""
    id_fields = IDENTITY_FIELDS.get(section_name, set())
    if not id_fields:
        return 1.0, 0
    id_pass = id_total = 0
    for f in id_fields:
        gv, pv = g.get(f), p.get(f)
        if _empty(gv) and _empty(pv):
            continue
        if f in _ID_DATES and (_empty(gv) or _empty(pv)):
            continue  # a year on one side only does not contradict the pairing; it is scored as an ordinary field
        id_total += 1
        if not _empty(gv) and not _empty(pv) and _field_passes(f, gv, pv):
            id_pass += 1
    if id_total == 0:
        return 1.0, 0
    return id_pass / id_total, id_total


def _direct_match(
    gi: list[dict],
    pi: list[dict],
    section_name: str,
    gate: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Identity matching. Among pairs whose identity pass rate reaches the gate, an optimal one-to-one
    assignment (Hungarian) maximizes the correct units (the identity rate only breaks ties), so list order
    never decides which of two equal identities pairs with which, and a lower gate never lowers a score.

    Returns ``(matched, missed_gt, spurious_pred)``.
    """
    sf = SECTION_SCHEMA_FIELDS.get(section_name, [])
    n, m = len(gi), len(pi)
    cost = np.zeros((n, m))  # a pair below the gate costs 0 and is never kept
    for a, g_ent in enumerate(gi):
        for b, p_ent in enumerate(pi):
            rate, _ = _identity_pass_rate(g_ent, p_ent, section_name)
            if rate >= gate:
                c, _, _ = _score_record(g_ent, p_ent, sf, NESTED_FIELDS.get(section_name))
                cost[a][b] = -(c + 1e-6 * (1 + rate))  # expected / predicted units do not depend on the pairing
    matched: list[tuple[int, int]] = []
    if n and m:
        rows, cols = linear_sum_assignment(cost)
        matched = sorted((int(a), int(b)) for a, b in zip(rows, cols, strict=False) if cost[a][b] < 0)
    used_g = {a for a, _ in matched}
    used_p = {b for _, b in matched}
    return matched, [i for i in range(n) if i not in used_g], [j for j in range(m) if j not in used_p]


_ID_DATES = frozenset({"startYear", "endYear"})

_BOOL_FIELDS = frozenset(
    {
        "hasPersonalPhoto",
        "currentlyWorkHere",
        "currentlyStudyHere",
        "currentlyVolunteerHere",
        "inProgress",
        "isRemote",
    }
)


def _nested_entries(ent: dict, key: str) -> list:
    """The non-blank entries of a nested list (positions, custom items); a single object counts as one entry."""
    v = ent.get(key)
    if isinstance(v, dict):
        v = [v]
    return [x for x in v if not _blank(x)] if isinstance(v, list) else []


def _score_nested(gl: list, pl: list, fields: Sequence[str]) -> tuple[int, int, int]:
    """Score two nested lists: an optimal one-to-one pairing (Hungarian) of entries that share a matching
    non-flag field, each pair scored field by field; unpaired entries count as missed / spurious units."""
    gd = [x for x in gl if isinstance(x, dict)]
    pd_ = [x for x in pl if isinstance(x, dict)]
    gbad = Counter(_key(x) for x in gl if not isinstance(x, dict))
    pbad = Counter(_key(x) for x in pl if not isinstance(x, dict))
    both = sum((gbad & pbad).values())
    c, e, q = both, sum(gbad.values()), sum(pbad.values())

    def _anchored(g: dict, p: dict) -> bool:  # an equal flag alone does not pair two entries
        return (
            any(
                f not in _BOOL_FIELDS
                and not _empty(g.get(f))
                and not _empty(p.get(f))
                and _field_passes(f, g.get(f), p.get(f))
                for f in fields
            )
            or _bullet_matches(_bullets(g), _bullets(p)) > 0
        )

    matched: list[tuple[int, int]] = []
    if gd and pd_:
        cost = np.zeros((len(gd), len(pd_)))
        for a, g in enumerate(gd):
            for b, p in enumerate(pd_):
                if _anchored(g, p):
                    cost[a][b] = -(_score_record(g, p, fields)[0] + 1e-6)
        rows, cols = linear_sum_assignment(cost)
        matched = [(int(a), int(b)) for a, b in zip(rows, cols, strict=False) if cost[a][b] < 0]
    for a, b in matched:
        rc, re_, rq = _score_record(gd[a], pd_[b], fields)
        c, e, q = c + rc, e + re_, q + rq
    used_g, used_p = {a for a, _ in matched}, {b for _, b in matched}
    e += sum(_cnt(x, fields) for i, x in enumerate(gd) if i not in used_g)
    q += sum(_cnt(x, fields) for j, x in enumerate(pd_) if j not in used_p)
    return c, e, q


def _score_record(
    g: dict,
    p: dict,
    fields: Sequence[str],
    nested: tuple[str, Sequence[str]] | None = None,
) -> tuple[int, int, int]:
    """Per-field scoring of a matched entity pair, its nested list included.  Returns ``(c, e, p)``."""
    c = e = q = 0
    for f in fields:
        gv, pv = g.get(f), p.get(f)
        if f in _BOOL_FIELDS and (isinstance(gv, bool) or isinstance(pv, bool)):
            if gv is None:
                gv = False
            if pv is None:
                pv = False
        ge, pe = _empty(gv), _empty(pv)
        if ge and pe:
            continue
        if not ge:
            e += 1
        if not pe:
            q += 1
        if not ge and not pe and _field_passes(f, gv, pv):
            c += 1

    gb, pb = _bullets(g), _bullets(p)
    e += len(gb)
    q += len(pb)
    c += _bullet_matches(gb, pb)

    if nested:
        key, nf = nested
        nc, ne, nq = _score_nested(_nested_entries(g, key), _nested_entries(p, key), nf)
        c, e, q = c + nc, e + ne, q + nq

    return c, e, q


def _cnt(ent: dict, sf: Sequence[str], nested: tuple[str, Sequence[str]] | None = None) -> int:
    """Count the scored units of an unmatched entity: non-empty fields, bullet lines and nested entries."""
    n = sum(1 for f in sf if not _empty(ent.get(f))) + len(_bullets(ent))
    if nested:
        key, nf = nested
        for x in _nested_entries(ent, key):
            n += _cnt(x, nf) if isinstance(x, dict) else 1
    return n


# ---------------------------------------------------------------------------
# Main scoring function
# ---------------------------------------------------------------------------


def score_resume_strict(
    gt: dict,
    pred: dict,
    sections: Sequence[SectionSpec],
    gate: float = DEFAULT_GATE,
) -> dict:
    """Score a single resume with ResumeBench rules.

    Per-field scoring with direct identity matching for entity-list sections,
    Hungarian alignment for keyword sections and skills.

    Returns a dict with top-level ``f1``, ``precision``, ``recall`` (section-
    averaged), ``correct``, ``expected``, ``predicted`` (unit totals), and
    ``sections`` mapping section name to per-section stats.
    """
    return _score_resume_strict(gt, pred, sections, gate)


def _score_resume_strict(
    gt: dict,
    pred: dict,
    sections: Sequence[SectionSpec],
    gate: float,
) -> dict:
    sec_results: dict[str, dict] = {}
    if not isinstance(gt, dict):
        gt = {}
    if not isinstance(pred, dict):  # malformed output: scored as an empty prediction
        pred = {}

    for spec in sections:
        name = spec.name

        if spec.kind == SectionKind.SINGLETON:
            g = gt.get(name, {}) or {}
            p = pred.get(name, {}) or {}
            if not isinstance(g, dict):
                g = {}
            if not isinstance(p, dict):
                p = {}
            if name == "references":  # status null (not mentioned) is no content: it adds no scored unit
                g = {} if g.get("status") is None else g
                p = {} if p.get("status") is None else p
            fields = list(spec.key_fields)
            c = e = q = 0

            if "fname" in fields and "lname" in fields:
                gn = " ".join(g.get(k).translate(_INVISIBLE) if isinstance(g.get(k), str) else "" for k in _NAME_PARTS)
                gn = " ".join(gn.split())
                pn = " ".join(p.get(k).translate(_INVISIBLE) if isinstance(p.get(k), str) else "" for k in _NAME_PARTS)
                pn = " ".join(pn.split())
                ge, pe = _empty(gn), _empty(pn)
                if not (ge and pe):
                    if not ge:
                        e += 1
                    if not pe:
                        q += 1
                    if not ge and not pe and _str_match(gn, pn) == 1.0:
                        c += 1
                fields = [f for f in fields if f not in _NAME_PARTS]

            for f in fields:
                gv, pv = g.get(f), p.get(f)
                if f in _BOOL_FIELDS and (isinstance(gv, bool) or isinstance(pv, bool)):
                    gv = False if gv is None else gv  # null ≡ false for flags
                    pv = False if pv is None else pv
                ge, pe = _empty(gv), _empty(pv)
                if ge and pe:
                    continue
                if not ge:
                    e += 1
                if not pe:
                    q += 1
                if not ge and not pe and _field_passes(f, gv, pv):
                    c += 1

        elif spec.kind == SectionKind.FLAT_LIST:
            gs_list: list[str] = []
            ps_list: list[str] = []
            for x in _unwrap_items(gt.get(name, [])):
                gs_list.extend(_skill_list(x))
            for x in _unwrap_items(pred.get(name, [])):
                ps_list.extend(_skill_list(x))
            # a skill that is not text is one unit on either side
            gnon = [_key(x) for x in gs_list if not isinstance(x, str) and not _blank(x)]
            pnon = [_key(x) for x in ps_list if not isinstance(x, str) and not _blank(x)]
            gs_list = list(
                {_key(s): s for s in _split_comma_skills(gs_list) if isinstance(s, str) and not _text_blank(s)}.values()
            )
            ps_list = list(
                {
                    _key(s): s
                    for s in _drop_lead_and(_split_comma_skills(ps_list), {_key(g) for g in gs_list})
                    if isinstance(s, str) and not _text_blank(s)
                }.values()
            )
            # a category that is not an object is one unit on either side, as in the entity sections
            gbad = [
                _key(x) for x in _unwrap_items(gt.get(name, [])) if not isinstance(x, dict) and not _blank(x)
            ] + gnon
            pbad = [
                _key(x) for x in _unwrap_items(pred.get(name, [])) if not isinstance(x, dict) and not _blank(x)
            ] + pnon
            both = sum((Counter(gbad) & Counter(pbad)).values())
            if not gs_list and not ps_list and not gbad and not pbad:
                continue
            m, _, _ = _rb_align_entities(
                [{"name": s} for s in gs_list],
                [{"name": s} for s in ps_list],
                ["name"],
            )
            c = sum(_str_match(gs_list[a], ps_list[b]) == 1.0 for a, b in m) + both
            e, q = len(gs_list) + len(gbad), len(ps_list) + len(pbad)

        elif spec.kind == SectionKind.ENTITY_LIST:
            raw_gi = [x for x in _unwrap_items(gt.get(name, [])) if not _blank(x)]
            gi = [x for x in raw_gi if isinstance(x, dict)]
            raw_pi = [x for x in _unwrap_items(pred.get(name, [])) if not _blank(x)]
            pi = [x for x in raw_pi if isinstance(x, dict)]
            # an item that is not an object is one unit on either side; equal ones (same key) match
            gbad = [_key(x) for x in raw_gi if not isinstance(x, dict)]
            pbad = [_key(x) for x in raw_pi if not isinstance(x, dict)]
            both = sum((Counter(gbad) & Counter(pbad)).values())
            bad = len(pbad) - both
            gmiss = len(gbad) - both
            if name == "interests":  # interests split at the skills separators, like skills (schema rule)
                gi, pi = _split_named_items(gi), _split_named_items(pi)
                gk = {_key(x.get("name")) for x in gi if isinstance(x.get("name"), str)}
                pi = [
                    {**x, "name": n} for x, n in zip(pi, _drop_lead_and([x.get("name") for x in pi], gk), strict=True)
                ]
            if not gi and not pi and not gbad and not pbad:
                continue
            sf = SECTION_SCHEMA_FIELDS.get(name, [])

            if name in KEYWORD_SECTIONS:
                mt, mgt, spr = _rb_align_entities(gi, pi, sf)
                c = e = q = 0
                for a, b in mt:
                    rc_, re_, rq = _score_record(gi[a], pi[b], sf)
                    c += rc_
                    e += re_
                    q += rq
                for idx in mgt:
                    e += _cnt(gi[idx], sf)
                for idx in spr:
                    q += _cnt(pi[idx], sf)
            else:
                c = e = q = 0
                nest = NESTED_FIELDS.get(name)
                if not gi:
                    for x in pi:
                        q += _cnt(x, sf, nest)
                elif not pi:
                    for x in gi:
                        e += _cnt(x, sf, nest)
                else:
                    matched, missed, spurious = _direct_match(
                        gi,
                        pi,
                        name,
                        gate,
                    )
                    for a, b in matched:
                        rc_, re_, rq = _score_record(gi[a], pi[b], sf, nest)
                        c += rc_
                        e += re_
                        q += rq
                    for idx in missed:
                        e += _cnt(gi[idx], sf, nest)
                    for idx in spurious:
                        q += _cnt(pi[idx], sf, nest)
            c += both
            e += both + gmiss
            q += both + bad
        else:
            continue

        if not e and not q:
            continue
        pr, rc, f1 = _prf(c, e, q)
        sec_results[name] = {
            "correct": c,
            "expected": e,
            "predicted": q,
            "f1": round(f1, 6),
            "precision": round(pr, 6),
            "recall": round(rc, 6),
        }

    n = len(sec_results)

    def mean_fn(k: str) -> float:
        # precision over the sections the output predicted, recall over the sections the label holds; F1 over all
        rows = [
            s
            for s in sec_results.values()
            if k == "f1" or (k == "precision" and s["predicted"]) or (k == "recall" and s["expected"])
        ]
        return sum(s[k] for s in rows) / len(rows) if rows else (1.0 if not n else 0.0)

    tc = sum(s["correct"] for s in sec_results.values())
    te = sum(s["expected"] for s in sec_results.values())
    tq = sum(s["predicted"] for s in sec_results.values())
    mp, mr, mf = _prf(tc, te, tq) if (te or tq) else (1.0, 1.0, 1.0)
    return {
        "f1": mean_fn("f1"),
        "precision": mean_fn("precision"),
        "recall": mean_fn("recall"),
        "micro_f1": mf,
        "micro_precision": mp,
        "micro_recall": mr,
        "correct": tc,
        "expected": te,
        "predicted": tq,
        "sections": sec_results,
    }

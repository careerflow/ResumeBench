"""Tests for ResumeBench scoring module."""

from __future__ import annotations

from resume_bench.grading.strict import (
    _direct_match,
    _field_passes,
    _identity_pass_rate,
    _score_record,
    normalize,
    score_resume_strict,
)
from resume_bench.schema.sections import SectionKind, SectionSpec

# ---------------------------------------------------------------------------
# normalize
# ---------------------------------------------------------------------------


class TestNormalize:
    def test_whitespace_collapsing(self):
        assert normalize("hello   world") == "hello world"

    def test_preserves_case(self):
        assert normalize("Hello World") == "Hello World"

    def test_folds_dashes(self):
        assert normalize("2020–2023") == "2020-2023"  # en dash
        assert normalize("self‐taught") == "self-taught"  # hyphen

    def test_folds_apostrophes(self):
        assert normalize("Master’s") == "Master's"

    def test_folds_quotes(self):
        assert normalize("“Hello”") == '"Hello"'

    def test_soft_hyphens_become_hyphens(self):
        assert normalize("re­sume") == "re-sume"

    def test_none_returns_empty(self):
        assert normalize(None) == ""


# ---------------------------------------------------------------------------
# _field_passes — type-appropriate field matching
# ---------------------------------------------------------------------------


class TestFieldPasses:
    def test_bool_match(self):
        assert _field_passes("inProgress", True, True) is True

    def test_bool_mismatch(self):
        assert _field_passes("inProgress", True, False) is False

    def test_bool_null_eq_false(self):
        assert _field_passes("currentlyWorkHere", None, False) is True

    def test_bool_null_ne_true(self):
        assert _field_passes("currentlyWorkHere", None, True) is False

    def test_bool_both_null(self):
        assert _field_passes("currentlyWorkHere", None, None) is True

    def test_int_match(self):
        assert _field_passes("startYear", 2020, 2020) is True

    def test_int_mismatch(self):
        assert _field_passes("startYear", 2020, 2021) is False

    def test_contact_case_insensitive(self):
        assert _field_passes("email", "John@Test.COM", "john@test.com") is True

    def test_location_case_insensitive(self):
        assert _field_passes("city", "New York", "new york") is True

    def test_entity_name_case_insensitive(self):
        assert _field_passes("company", "Google", "google") is True

    def test_entity_name_matches_exactly(self):
        assert _field_passes("company", "Google", "Google") is True

    def test_section_title_colon_not_stripped(self):
        assert _field_passes("sectionTitle", "EDUCATION", "EDUCATION:") is False

    def test_section_title_both_colons(self):
        assert _field_passes("sectionTitle", "EDUCATION:", "EDUCATION:") is True

    def test_section_title_neither_colon(self):
        assert _field_passes("sectionTitle", "EDUCATION", "EDUCATION") is True

    def test_section_title_mismatch(self):
        assert _field_passes("sectionTitle", "EDUCATION", "EXPERIENCE") is False


# ---------------------------------------------------------------------------
# _identity_pass_rate
# ---------------------------------------------------------------------------


class TestIdentityPassRate:
    def test_all_match(self):
        g = {"organization": "Google", "position": "SWE", "startYear": 2020, "endYear": 2023}
        p = {"organization": "Google", "position": "SWE", "startYear": 2020, "endYear": 2023}
        rate, _total = _identity_pass_rate(g, p, "volunteering")
        assert rate == 1.0

    def test_one_mismatch(self):
        g = {"organization": "Google", "position": "SWE", "startYear": 2020}
        p = {"organization": "Meta", "position": "SWE", "startYear": 2020}
        rate, total = _identity_pass_rate(g, p, "volunteering")
        assert rate < 1.0
        assert total == 3

    def test_both_empty_skipped(self):
        g = {"organization": "Google"}
        p = {"organization": "Google"}
        rate, total = _identity_pass_rate(g, p, "volunteering")
        assert rate == 1.0
        assert total == 1


# ---------------------------------------------------------------------------
# _direct_match
# ---------------------------------------------------------------------------


class TestDirectMatch:
    def test_exact_match(self):
        gi = [{"organization": "Google", "position": "SWE", "startYear": 2020}]
        pi = [{"organization": "Google", "position": "SWE", "startYear": 2020}]
        matched, missed, spurious = _direct_match(gi, pi, "volunteering", 1.0)
        assert matched == [(0, 0)]
        assert missed == []
        assert spurious == []

    def test_no_match_at_gate_1(self):
        gi = [{"organization": "Google", "position": "SWE", "startYear": 2020}]
        pi = [{"organization": "Meta", "position": "SWE", "startYear": 2020}]
        matched, missed, spurious = _direct_match(gi, pi, "volunteering", 1.0)
        assert matched == []
        assert missed == [0]
        assert spurious == [0]

    def test_partial_match_at_lower_gate(self):
        gi = [{"organization": "Google", "position": "SWE", "startYear": 2020}]
        pi = [{"organization": "Meta", "position": "SWE", "startYear": 2020}]
        matched, _, _ = _direct_match(gi, pi, "volunteering", 0.5)
        assert len(matched) == 1

    def test_multiple_entities(self):
        gi = [
            {"organization": "Google", "position": "SWE", "startYear": 2020},
            {"organization": "Meta", "position": "PM", "startYear": 2021},
        ]
        pi = [
            {"organization": "Meta", "position": "PM", "startYear": 2021},
            {"organization": "Google", "position": "SWE", "startYear": 2020},
        ]
        matched, missed, spurious = _direct_match(gi, pi, "volunteering", 1.0)
        assert len(matched) == 2
        assert missed == []
        assert spurious == []


# ---------------------------------------------------------------------------
# score_resume_strict — basics (singleton, name composition)
# ---------------------------------------------------------------------------


class TestStrictBasics:
    def _sections(self):
        return (SectionSpec("basics", SectionKind.SINGLETON, ("prefix", "fname", "lname", "suffix", "email", "phone")),)

    def test_perfect(self):
        gt = {"basics": {"fname": "John", "lname": "Doe", "email": "j@t.com", "phone": "123"}}
        pred = {"basics": {"fname": "John", "lname": "Doe", "email": "j@t.com", "phone": "123"}}
        r = score_resume_strict(gt, pred, self._sections())
        assert r["f1"] == 1.0

    def test_empty_not_free(self):
        gt = {"basics": {"fname": "John", "lname": "Doe"}}
        pred = {"basics": {"fname": "John", "lname": "Doe"}}
        r = score_resume_strict(gt, pred, self._sections())
        assert r["sections"]["basics"]["correct"] == 1
        assert r["sections"]["basics"]["expected"] == 1
        assert r["f1"] == 1.0

    def test_name_mismatch(self):
        gt = {"basics": {"fname": "John", "lname": "Doe", "email": "j@t.com"}}
        pred = {"basics": {"fname": "Jane", "lname": "Doe", "email": "j@t.com"}}
        r = score_resume_strict(gt, pred, self._sections())
        assert r["sections"]["basics"]["correct"] == 1  # email matches
        assert r["sections"]["basics"]["expected"] == 2  # name + email

    def test_name_includes_prefix_suffix(self):
        gt = {"basics": {"prefix": "Dr.", "fname": "Ada", "lname": "Lovelace", "suffix": "PhD"}}
        pred = {"basics": {"prefix": "Dr.", "fname": "Ada", "lname": "Lovelace", "suffix": "PhD"}}
        r = score_resume_strict(gt, pred, self._sections())
        assert r["f1"] == 1.0
        assert r["sections"]["basics"]["expected"] == 1  # only composed name

    def test_name_prefix_mismatch(self):
        gt = {"basics": {"prefix": "Dr.", "fname": "Ada", "lname": "Lovelace"}}
        pred = {"basics": {"fname": "Ada", "lname": "Lovelace"}}
        r = score_resume_strict(gt, pred, self._sections())
        # "Dr. Ada Lovelace" vs "Ada Lovelace" → mismatch
        assert r["sections"]["basics"]["correct"] == 0

    def test_contact_case_insensitive(self):
        gt = {"basics": {"fname": "John", "lname": "Doe", "email": "J@T.COM"}}
        pred = {"basics": {"fname": "John", "lname": "Doe", "email": "j@t.com"}}
        r = score_resume_strict(gt, pred, self._sections())
        assert r["sections"]["basics"]["correct"] == 2  # name + email


# ---------------------------------------------------------------------------
# score_resume_strict — entity list (per-field scoring)
# ---------------------------------------------------------------------------


class TestStrictEntityList:
    def _sections(self):
        return (SectionSpec("experience", SectionKind.ENTITY_LIST, ("company", "position"), score_description=True),)

    def test_perfect_entity(self):
        gt = {"experience": [{"company": "Google", "positions": [{"title": "SWE"}]}]}
        pred = {"experience": [{"company": "Google", "positions": [{"title": "SWE"}]}]}
        r = score_resume_strict(gt, pred, self._sections())
        assert r["f1"] == 1.0

    def test_per_field_partial_credit(self):
        gt = {
            "experience": [
                {
                    "company": "Google",
                    "positions": [{"title": "SWE", "startYear": 2020}],
                    "description": ["A", "B", "C"],
                }
            ],
        }
        pred = {
            "experience": [
                {
                    "company": "Google",
                    "positions": [{"title": "SWE", "startYear": 2020}],
                    "description": ["A", "WRONG", "C"],
                }
            ],
        }
        r = score_resume_strict(gt, pred, self._sections())
        sec = r["sections"]["experience"]
        assert sec["correct"] == 5  # company + title + startYear + A + C
        assert sec["expected"] == 6

    def test_identity_mismatch_gives_zero(self):
        gt = {"experience": [{"company": "Google", "positions": [{"title": "SWE", "startYear": 2020}]}]}
        pred = {"experience": [{"company": "Meta", "positions": [{"title": "PM", "startYear": 2021}]}]}
        r = score_resume_strict(gt, pred, self._sections(), gate=1.0)
        assert r["sections"]["experience"]["correct"] == 0

    def test_missed_entity(self):
        gt = {
            "experience": [
                {"company": "Google", "positions": [{"title": "SWE"}]},
                {"company": "Meta", "positions": [{"title": "PM"}]},
            ]
        }
        pred = {"experience": [{"company": "Google", "positions": [{"title": "SWE"}]}]}
        r = score_resume_strict(gt, pred, self._sections())
        sec = r["sections"]["experience"]
        assert sec["expected"] > sec["predicted"]

    def test_spurious_entity(self):
        gt = {"experience": [{"company": "Google", "positions": [{"title": "SWE"}]}]}
        pred = {
            "experience": [
                {"company": "Google", "positions": [{"title": "SWE"}]},
                {"company": "Fake", "positions": [{"title": "PM"}]},
            ]
        }
        r = score_resume_strict(gt, pred, self._sections())
        sec = r["sections"]["experience"]
        assert sec["predicted"] > sec["expected"]

    def test_empty_both_skipped(self):
        r = score_resume_strict({}, {}, self._sections())
        assert "experience" not in r["sections"]

    def test_experience_order_independent(self):
        gt = {
            "experience": [
                {"company": "Google", "positions": [{"title": "SWE"}]},
                {"company": "Meta", "positions": [{"title": "PM"}]},
            ]
        }
        pred = {
            "experience": [
                {"company": "Meta", "positions": [{"title": "PM"}]},
                {"company": "Google", "positions": [{"title": "SWE"}]},
            ]
        }
        r = score_resume_strict(gt, pred, self._sections())
        assert r["f1"] == 1.0


# ---------------------------------------------------------------------------
# score_resume_strict — flat list (skills)
# ---------------------------------------------------------------------------


class TestStrictSkills:
    def _sections(self):
        return (SectionSpec("skills", SectionKind.FLAT_LIST, ()),)

    def test_perfect(self):
        gt = {"skills": [{"category": "Lang", "skills": ["Python", "Go"]}]}
        pred = {"skills": [{"category": "Lang", "skills": ["Python", "Go"]}]}
        r = score_resume_strict(gt, pred, self._sections())
        assert r["sections"]["skills"]["correct"] == 2
        assert r["f1"] == 1.0

    def test_missing_skill(self):
        gt = {"skills": [{"category": "X", "skills": ["Python", "Go", "Rust"]}]}
        pred = {"skills": [{"category": "X", "skills": ["Python", "Go"]}]}
        r = score_resume_strict(gt, pred, self._sections())
        assert r["sections"]["skills"]["correct"] == 2
        assert r["sections"]["skills"]["expected"] == 3

    def test_skills_order_independent(self):
        gt = {"skills": [{"skills": ["Python", "Go"]}]}
        pred = {"skills": [{"skills": ["Go", "Python"]}]}
        r = score_resume_strict(gt, pred, self._sections())
        assert r["f1"] == 1.0


# ---------------------------------------------------------------------------
# score_resume_strict — keyword sections (Hungarian alignment)
# ---------------------------------------------------------------------------


class TestStrictKeywordSections:
    def test_languages_order_independent(self):
        gt = {"languages": [{"name": "French"}, {"name": "English"}]}
        pred = {"languages": [{"name": "English"}, {"name": "French"}]}
        sections = (SectionSpec("languages", SectionKind.ENTITY_LIST, ("name",)),)
        r = score_resume_strict(gt, pred, sections)
        assert r["sections"]["languages"]["correct"] == 2

    def test_total_mismatch_rejected(self):
        """Completely mismatched entities should not be paired by Hungarian."""
        gt = {"languages": [{"name": "French"}]}
        pred = {"languages": [{"name": "Mandarin"}]}
        sections = (SectionSpec("languages", SectionKind.ENTITY_LIST, ("name",)),)
        r = score_resume_strict(gt, pred, sections)
        sec = r["sections"]["languages"]
        assert sec["correct"] == 0
        assert sec["expected"] == 1
        assert sec["predicted"] == 1

    def test_partial_match_still_paired(self):
        """Entities with at least one matching field should still be paired."""
        gt = {"publications": [{"name": "Paper A", "date": "2023"}]}
        pred = {"publications": [{"name": "Paper A", "date": "2024"}]}
        sections = (SectionSpec("publications", SectionKind.ENTITY_LIST, ("name",)),)
        r = score_resume_strict(gt, pred, sections)
        sec = r["sections"]["publications"]
        assert sec["correct"] == 1
        assert sec["expected"] == 2


# ---------------------------------------------------------------------------
# score_resume_strict — personalSummary
# ---------------------------------------------------------------------------


class TestStrictPersonalSummary:
    def _sections(self):
        return (SectionSpec("personalSummary", SectionKind.ENTITY_LIST, ("text",)),)

    def test_perfect(self):
        gt = {"personalSummary": {"text": "Expert engineer with 10 years experience."}}
        pred = {"personalSummary": {"text": "Expert engineer with 10 years experience."}}
        r = score_resume_strict(gt, pred, self._sections())
        assert r["f1"] == 1.0

    def test_mismatch(self):
        gt = {"personalSummary": {"text": "Expert engineer."}}
        pred = {"personalSummary": {"text": "Junior developer."}}
        r = score_resume_strict(gt, pred, self._sections())
        assert r["sections"]["personalSummary"]["correct"] == 0

    def test_both_empty_bare_string_skipped(self):
        r = score_resume_strict(
            {"personalSummary": ""},
            {"personalSummary": ""},
            self._sections(),
        )
        assert "personalSummary" not in r["sections"]


# ---------------------------------------------------------------------------
# score_resume_strict — section averaging
# ---------------------------------------------------------------------------


class TestStrictSectionAveraging:
    def test_equal_weight(self):
        sections = (
            SectionSpec("basics", SectionKind.SINGLETON, ("fname", "lname", "email")),
            SectionSpec("skills", SectionKind.FLAT_LIST, ()),
        )
        gt = {
            "basics": {"fname": "John", "lname": "Doe", "email": "j@t.com"},
            "skills": [{"category": "X", "skills": ["Python", "Go"]}],
        }
        pred = {
            "basics": {"fname": "John", "lname": "Doe", "email": "j@t.com"},
            "skills": [{"category": "X", "skills": ["Python"]}],
        }
        r = score_resume_strict(gt, pred, sections)
        basics_f1 = r["sections"]["basics"]["f1"]
        skills_f1 = r["sections"]["skills"]["f1"]
        expected_avg = (basics_f1 + skills_f1) / 2
        assert abs(r["f1"] - expected_avg) < 1e-6


# ---------------------------------------------------------------------------
# score_resume_strict — case sensitivity
# ---------------------------------------------------------------------------


class TestStrictCaseInsensitive:
    def _sections(self):
        return (SectionSpec("basics", SectionKind.SINGLETON, ("fname", "lname", "email")),)

    def test_case_mismatch_not_penalized(self):
        gt = {"basics": {"fname": "John", "lname": "Doe"}}
        pred = {"basics": {"fname": "john", "lname": "doe"}}
        r = score_resume_strict(gt, pred, self._sections())
        assert r["f1"] == 1.0


# ---------------------------------------------------------------------------
# score_resume_strict — gate threshold
# ---------------------------------------------------------------------------


class TestStrictGate:
    def _sections(self):
        return (SectionSpec("experience", SectionKind.ENTITY_LIST, ("company", "position"), score_description=True),)

    def test_gate_zero_matches_everything(self):
        gt = {"experience": [{"company": "Google", "positions": [{"title": "SWE"}]}]}
        pred = {"experience": [{"company": "Wrong", "positions": [{"title": "Wrong"}]}]}
        r = score_resume_strict(gt, pred, self._sections(), gate=0.0)
        assert r["sections"]["experience"]["correct"] == 0
        assert r["sections"]["experience"]["expected"] == 2
        assert r["sections"]["experience"]["predicted"] == 2


# ---------------------------------------------------------------------------
# grade_single_strict integration
# ---------------------------------------------------------------------------


class TestGradeSingleStrict:
    def test_end_to_end(self):
        from resume_bench.grading.grader import grade_single_strict

        gt = {
            "basics": {"fname": "John", "lname": "Doe", "email": "j@test.com"},
            "experience": [{"company": "Google", "position": "SWE"}],
            "skills": [{"category": "Lang", "skills": ["Python"]}],
        }
        result = grade_single_strict(gt, gt)
        assert result["f1"] == 1.0
        assert "sections" in result

    def test_case_mismatch_not_penalized(self):
        from resume_bench.grading.grader import grade_single_strict

        gt = {"basics": {"fullName": "John Doe"}}
        pred = {"basics": {"fullName": "john doe"}}

        r = grade_single_strict(gt, pred)
        assert r["f1"] == 1.0


# ---------------------------------------------------------------------------
# Unicode NFC normalization
# ---------------------------------------------------------------------------


class TestUnicodeNFC:
    def test_nfc_nfd_match(self):
        """NFC and NFD representations of the same accented char must match."""
        import unicodedata

        nfc = unicodedata.normalize("NFC", "resumé")  # composed e-acute
        nfd = unicodedata.normalize("NFD", "resumé")  # e + combining acute
        assert normalize(nfc) == normalize(nfd)


# ---------------------------------------------------------------------------
# Ligature folding
# ---------------------------------------------------------------------------


class TestLigatureFolding:
    def test_fi_ligature(self):
        assert normalize("ﬁnance") == normalize("finance")

    def test_fl_ligature(self):
        assert normalize("ﬂow") == normalize("flow")

    def test_ffi_ligature(self):
        assert normalize("oﬃce") == normalize("office")


# ---------------------------------------------------------------------------
# _score_record — boolean null coercion
# ---------------------------------------------------------------------------


class TestScoreRecordBoolNull:
    """Verify null boolean fields are coerced to false in _score_record,
    not just in _field_passes: a null label value with a false prediction
    scores (c=1, e=1, p=1), not (c=0, e=0, p=1)."""

    def test_null_gt_false_pred_scores_correct(self):
        g = {"company": "Google", "position": "SWE", "currentlyWorkHere": None}
        p = {"company": "Google", "position": "SWE", "currentlyWorkHere": False}
        c, e, q = _score_record(g, p, ["company", "position", "currentlyWorkHere"])
        assert c == 3 and e == 3 and q == 3, f"Expected (3,3,3) got ({c},{e},{q})"

    def test_null_gt_true_pred_one_mismatch(self):
        g = {"company": "Google", "currentlyWorkHere": None}
        p = {"company": "Google", "currentlyWorkHere": True}
        c, e, q = _score_record(g, p, ["company", "currentlyWorkHere"])
        assert c == 1 and e == 2 and q == 2, f"Expected (1,2,2) got ({c},{e},{q})"

    def test_both_null_bools_skip(self):
        """Both null → neither is bool → no coercion → field skipped."""
        g = {"company": "Google", "currentlyWorkHere": None}
        p = {"company": "Google", "currentlyWorkHere": None}
        c, e, q = _score_record(g, p, ["company", "currentlyWorkHere"])
        assert c == 1 and e == 1 and q == 1, f"Expected (1,1,1) got ({c},{e},{q})"

    def test_non_bool_null_still_empty(self):
        """null on a non-boolean field is still treated as empty."""
        g = {"company": "Google", "city": None}
        p = {"company": "Google", "city": "NYC"}
        _c, e, q = _score_record(g, p, ["company", "city"])
        assert e == 1 and q == 2, f"city=null should not count as expected, got e={e} q={q}"


# ---------------------------------------------------------------------------
# URL dict comparison
# ---------------------------------------------------------------------------


class TestURLDictComparison:
    def test_dict_key_order_independent(self):
        """URL dicts with same content but different key order must match."""
        g = {"href": "https://example.com", "label": "Example"}
        p = {"label": "Example", "href": "https://example.com"}
        assert _field_passes("url", g, p) is True

    def test_dict_value_mismatch(self):
        g = {"href": "https://a.com", "label": "A"}
        p = {"href": "https://b.com", "label": "A"}
        assert _field_passes("url", g, p) is False

    def test_dict_vs_none(self):
        """Dict compared to non-dict falls through to string comparison."""
        g = {"href": "https://x.com"}
        assert _field_passes("url", g, None) is False

    def test_dict_extra_key(self):
        g = {"href": "https://x.com", "label": "X"}
        p = {"href": "https://x.com"}
        assert _field_passes("url", g, p) is False

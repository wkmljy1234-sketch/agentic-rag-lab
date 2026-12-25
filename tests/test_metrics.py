from agentic_rag_lab.agents.baselines import parse_answer
from agentic_rag_lab.evaluation.metrics import citation_recall, title_coverage
from agentic_rag_lab.text import exact_match, extract_citations, normalize_answer, token_f1


def test_hotpot_style_normalization_and_answer_metrics():
    assert normalize_answer("The Ed Wood film!") == normalize_answer("ed wood film")
    assert exact_match("yes", "Yes.") == 1.0
    assert exact_match("no", "yes") == 0.0
    assert token_f1("Scott Derrickson", "Scott Derrickson") == 1.0
    assert 0.0 < token_f1("Scott Derrickson director", "Scott Derrickson") < 1.0


def test_citation_extraction_and_canonical_answer_parsing():
    known = {"Ed Wood (film)", "Scott Derrickson"}
    raw = "yes\nSources: [Scott Derrickson]; [Ed Wood (film)]; [Made Up Source]"
    answer, citations = parse_answer(raw, known)
    assert answer == "yes"
    assert citations == ["Scott Derrickson", "Ed Wood (film)"]
    assert extract_citations(raw) == ["Scott Derrickson", "Ed Wood (film)", "Made Up Source"]


def test_evidence_coverage_metrics_treat_missing_citations_explicitly():
    gold = ["Doc A", "Doc B"]
    assert title_coverage(gold, ["doc a", "Doc C"]) == 0.5
    assert citation_recall(gold, ["Doc A"]) == 0.5
    assert citation_recall(gold, []) is None

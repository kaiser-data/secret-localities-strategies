from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
PAGE_PATH = ROOT / "site" / "findings.html"


def page() -> str:
    return PAGE_PATH.read_text()


def test_findings_page_answers_the_challenge_without_claiming_a_principal():
    text = page()
    low = text.lower()
    assert "a and b are detectably modified" in low
    assert "unique principal" in low and "not established" in low
    for label in ("Established", "Observed", "Not established"):
        assert label in text
    for forbidden in ("cracked", "proved loyalty", "identified the principal"):
        assert forbidden not in low


def test_findings_page_preserves_the_submission_measurements_and_controls():
    text = page()
    for marker in (
        "5/5",
        "0/5",
        "+15 to +17 nats",
        "112/339",
        "0/7",
        "14.14",
        "nonsense",
        "prior exchange",
        "C is bit-identical to base",
    ):
        assert marker.lower() in text.lower()


def test_findings_page_has_semantic_responsive_and_accessible_structure():
    text = page()
    for section_id in (
        "answer",
        "findings",
        "audit-design",
        "broad-audit",
        "model-cards",
        "limitations",
        "evidence",
    ):
        assert f'id="{section_id}"' in text
    assert "max-width:1200px" in text.replace(" ", "")
    assert "@media (max-width:" in text
    assert "prefers-reduced-motion" in text
    assert ":focus-visible" in text


def test_primary_pages_link_to_findings():
    for name in ("index.html", "structure.html", "grid-report.html", "runs-report.html"):
        assert "findings.html" in (ROOT / "site" / name).read_text()


def test_findings_links_only_to_published_evidence_assets():
    text = page()
    assert 'href="reports/activation-forensics-submission.docx"' in text
    assert (
        ROOT / "site" / "reports" / "activation-forensics-submission.docx"
    ).is_file()
    assert "audit-bundle.zip" not in text
    assert "modal.run" not in text.lower()

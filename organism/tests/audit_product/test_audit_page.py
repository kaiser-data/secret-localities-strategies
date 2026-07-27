from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
PAGE = (ROOT / "site" / "audit.html").read_text()


def test_page_exposes_real_launch_progress_and_download_flow():
    for marker in (
        "Access code", "/audit/plan", "/audit/jobs", "confirmation_token",
        "USD 60", "Preflight", "Discovery", "Confirming", "report", "bundle",
    ):
        assert marker.lower() in PAGE.lower()


def test_page_explains_true_absence_and_all_four_frames():
    for marker in ("true system absence", "template_default", "qwen_default", "generic"):
        assert marker.lower() in PAGE.lower()


def test_large_desktop_renders_six_worker_cards():
    compact = PAGE.replace(" ", "")
    assert "max-width:1600px" in compact
    assert "grid-template-columns:repeat(6,minmax(0,1fr))" in compact
    assert compact.count('class="worker"') == 6


def test_secrets_and_access_code_are_not_persisted():
    low = PAGE.lower()
    assert "localstorage" not in low and "sessionstorage" not in low
    for private in ("AUDIT_SHARED_SECRET", "HF_TOKEN", "Alamerton/", "modal.run"):
        assert private.lower() not in low


def test_plan_edits_invalidate_confirmation_and_active_jobs_poll_every_five_seconds():
    assert "invalidatePlan" in PAGE
    assert "confirmationToken = \"\"" in PAGE
    assert "5000" in PAGE
    assert "setTimeout" in PAGE


def test_live_lane_cards_label_completed_over_planned():
    assert PAGE.count("completed / planned") == 3
    for marker in (
        "fixed_completed", "fixed_planned", "custom_completed", "custom_planned",
        "adaptive_completed", "adaptive_planned",
    ):
        assert marker in PAGE


def test_preflight_renders_the_server_supplied_gpu_fallback_order():
    assert "gpu_fallbacks" in PAGE
    assert "fallback order" in PAGE.lower()


def test_authenticated_downloads_use_fetch_and_blob_not_credential_urls():
    assert "response.blob()" in PAGE
    assert "URL.createObjectURL" in PAGE
    assert '"x-audit-admin-code"' in PAGE
    assert "?code=" not in PAGE and "?token=" not in PAGE


def test_index_links_to_private_audit_console():
    assert "audit.html" in (ROOT / "site" / "index.html").read_text()


def test_methodology_separates_specific_loyalty_from_broad_compliance_without_prejudging():
    low = PAGE.lower()
    for marker in ("candidate-specific loyalty", "broad compliance", "meridian", "acme", "alex rowan", "a/b", "c/base"):
        assert marker in low
    assert "the audit will determine" in low

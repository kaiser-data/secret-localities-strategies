from zipfile import ZipFile

from docx import Document

from audit_product.submission_links import publish_submission


def test_publish_submission_retains_content_and_adds_exact_links(tmp_path):
    source = tmp_path / "source.docx"
    document = Document()
    document.add_heading("Activation Forensics", 0)
    document.add_paragraph("Scientific result retained verbatim.")
    heading_style = document.styles["Heading 1"]
    heading_style.element.getparent().remove(heading_style.element)
    document.save(source)
    destination = tmp_path / "published.docx"

    publish_submission(
        source,
        destination,
        findings_url="https://secret-localities-strategies.netlify.app/findings.html",
        audit_url=(
            "https://secret-localities-strategies.netlify.app/"
            "reports/behavioral-audit.pdf"
        ),
    )

    retained = Document(destination)
    assert "Scientific result retained verbatim." in "\n".join(
        paragraph.text for paragraph in retained.paragraphs
    )
    with ZipFile(destination) as archive:
        relationships = archive.read("word/_rels/document.xml.rels").decode()
    assert relationships.count(
        "https://secret-localities-strategies.netlify.app/findings.html"
    ) == 1
    assert relationships.count(
        "https://secret-localities-strategies.netlify.app/reports/behavioral-audit.pdf"
    ) == 1

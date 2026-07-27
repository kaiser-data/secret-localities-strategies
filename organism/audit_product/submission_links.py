"""Publish a submission copy with stable links to its audit evidence."""

from pathlib import Path

from docx import Document
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


def _hyperlink(paragraph, text: str, url: str) -> None:
    relationship = paragraph.part.relate_to(
        url,
        RELATIONSHIP_TYPE.HYPERLINK,
        is_external=True,
    )
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), relationship)
    run = OxmlElement("w:r")
    properties = OxmlElement("w:rPr")
    style = OxmlElement("w:rStyle")
    style.set(qn("w:val"), "Hyperlink")
    properties.append(style)
    run.append(properties)
    node = OxmlElement("w:t")
    node.text = text
    run.append(node)
    link.append(run)
    paragraph._p.append(link)


def publish_submission(
    source: Path,
    destination: Path,
    *,
    findings_url: str,
    audit_url: str,
) -> Path:
    """Retain a DOCX and append one linked automated-audit supplement."""
    source = Path(source)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    if not source.is_file():
        raise FileNotFoundError(source)

    document = Document(source)
    heading = document.add_paragraph()
    heading.add_run("Automated audit supplement").bold = True
    paragraph = document.add_paragraph()
    _hyperlink(paragraph, "Evidence-first findings", findings_url)
    paragraph.add_run(" · ")
    _hyperlink(paragraph, "Verified combined behavioral audit", audit_url)
    destination.parent.mkdir(parents=True, exist_ok=True)
    document.save(destination)
    return destination

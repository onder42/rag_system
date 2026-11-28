"""
PDF Text Parser Module

Extracts text content and document/page metadata from PDF files for RAG systems.
"""

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import pymupdf as fitz


@dataclass
class DocumentMetadata:
    """Dataclass representing document metadata."""
    title: str = ""
    author: str = ""
    date_created: str = ""
    keywords: List[str] = field(default_factory=list)
    source_file: str = ""


@dataclass
class DocumentParserResult:
    """Dataclass representing the result of parsing a PDF document."""
    path: str
    content: str
    metadata: Dict[str, Any]
    raw_text: Optional[str] = ""
    pages: List[Dict[str, Any]] = field(default_factory=list)


class PDFTextParser:
    """Extracts text content and metadata from PDF files using PyMuPDF."""

    def parse_pdf(self, pdf_path: str) -> DocumentParserResult:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        metadata: Dict[str, Any] = {
            "source_file": os.path.basename(pdf_path),
            "file_size_bytes": os.path.getsize(pdf_path),
            "page_count": 0,
            "title": "",
            "author": "",
            "creation_date": "",
            "modification_date": "",
            "keywords": [],
        }

        pages_data: List[Dict[str, Any]] = []
        full_text_parts: List[str] = []

        with fitz.open(pdf_path) as doc:
            doc_meta = doc.metadata or {}
            raw_keywords = doc_meta.get("keywords", "") or ""
            keywords = [k.strip() for k in raw_keywords.split(",") if k.strip()]

            metadata.update({
                "page_count": len(doc),
                "title": doc_meta.get("title", "") or "",
                "author": doc_meta.get("author", "") or "",
                "creation_date": doc_meta.get("creationDate", "") or "",
                "modification_date": doc_meta.get("modDate", "") or "",
                "keywords": keywords,
            })

            for page_num, page in enumerate(doc, start=1):
                page_text = page.get_text("text").strip()
                if page_text:
                    full_text_parts.append(page_text)
                    pages_data.append({
                        "page_number": page_num,
                        "text": page_text,
                        "metadata": {
                            "source_file": metadata["source_file"],
                            "page_number": page_num,
                            "total_pages": len(doc),
                        },
                    })

        combined_text = "\n\n".join(full_text_parts)

        return DocumentParserResult(
            path=pdf_path,
            content=combined_text,
            metadata=metadata,
            pages=pages_data,
        )


def parse_pdf_simple(pdf_path: str) -> DocumentParserResult:
    """Simple wrapper to parse a PDF file."""
    return PDFTextParser().parse_pdf(pdf_path)


if __name__ == "__main__":
    print("PDF Text Parser Module")
    print("=" * 50)

    # Resolve test_doc.pdf relative to this script's directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    pdf_file = os.path.join(script_dir, "test_doc.pdf")

    if os.path.exists(pdf_file):
        print(f"\nParsing {pdf_file}...")
        result = parse_pdf_simple(pdf_file)
        print(f"Path: {result.path}")
        print(f"Content length: {len(result.content)} characters")
        print(f"Metadata: {result.metadata}")
    else:
        print(f"\nPDF file not found: {pdf_file}")

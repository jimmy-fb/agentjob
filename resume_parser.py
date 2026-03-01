"""
Resume Parser
=============
Extracts text from your PDF resume so the AI can work with it.

HOW IT WORKS:
1. Opens your PDF resume using pdfplumber
2. Extracts text from every page
3. Joins it all into one string
4. Caches the result so we don't re-read the file for every job

LEARNING NOTES:
- pdfplumber is better than PyPDF2 for text extraction (handles tables, columns)
- We use a simple cache (just a variable) since the resume doesn't change during a run
- The extracted text is what gets sent to GPT for tailoring
"""

import logging
from pathlib import Path

import pdfplumber

logger = logging.getLogger(__name__)

# Simple cache: stores parsed text so we don't re-read the PDF for every job
_resume_cache: dict[str, str] = {}


def parse_resume(pdf_path: str) -> str:
    """
    Extract all text from a PDF resume.

    LEARNING NOTE:
    pdfplumber opens each page of the PDF and extracts text.
    We join all pages with newlines. This gives us a plain-text
    version of the resume that we can send to GPT.

    Args:
        pdf_path: Path to the PDF resume file

    Returns:
        Full text content of the resume

    Raises:
        FileNotFoundError: If the PDF file doesn't exist
        Exception: If pdfplumber can't read the PDF
    """
    # Check cache first
    if pdf_path in _resume_cache:
        logger.info("Using cached resume text")
        return _resume_cache[pdf_path]

    # Verify the file exists
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Resume not found at '{pdf_path}'. "
            f"Please place your PDF resume at this path."
        )

    if not path.suffix.lower() == ".pdf":
        raise ValueError(f"Expected a PDF file, got '{path.suffix}'")

    logger.info(f"Parsing resume from: {pdf_path}")

    # Extract text from all pages
    full_text = []

    with pdfplumber.open(pdf_path) as pdf:
        logger.info(f"Resume has {len(pdf.pages)} page(s)")

        for i, page in enumerate(pdf.pages):
            page_text = page.extract_text()
            if page_text:
                full_text.append(page_text)
                logger.debug(f"  Page {i+1}: extracted {len(page_text)} characters")
            else:
                logger.warning(f"  Page {i+1}: no text found (might be an image-based PDF)")

    if not full_text:
        raise ValueError(
            "Could not extract any text from the resume PDF. "
            "This might be a scanned/image-based PDF. "
            "Try using a text-based PDF instead."
        )

    result = "\n\n".join(full_text)

    # Cache the result
    _resume_cache[pdf_path] = result
    logger.info(f"Successfully extracted {len(result)} characters from resume")

    return result


def clear_cache():
    """Clear the resume cache. Useful if you update your resume mid-session."""
    _resume_cache.clear()
    logger.info("Resume cache cleared")


# ============================================================
# Quick test - run this file directly to test parsing
# ============================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    import sys
    pdf_file = sys.argv[1] if len(sys.argv) > 1 else "base_resume.pdf"

    try:
        text = parse_resume(pdf_file)
        print(f"\n{'='*60}")
        print("EXTRACTED RESUME TEXT:")
        print(f"{'='*60}")
        print(text)
        print(f"\n{'='*60}")
        print(f"Total characters: {len(text)}")
    except FileNotFoundError as e:
        print(f"Error: {e}")
    except ValueError as e:
        print(f"Error: {e}")

"""
PDF Resume Generator
====================
Generates clean, professional PDF resumes from the AI-tailored data.

HOW IT WORKS:
1. Takes a TailoredResume dataclass (output from resume_tailor.py)
2. Uses fpdf2 to create a new PDF document
3. Lays out sections: header, summary, skills, experience, education
4. Saves the PDF to the output/ directory

LEARNING NOTES:
- fpdf2 is a simple PDF library - you set fonts, positions, and write text
- The coordinate system starts at top-left (0,0), measured in mm
- We use a clean, professional layout with consistent spacing
- The output filename includes the company name and date for organization
- GPT often returns Unicode chars (en-dash, bullets, smart quotes) that
  the built-in Helvetica font can't render. We sanitize text to ASCII.
"""

import logging
import re
from datetime import date
from pathlib import Path

from fpdf import FPDF

# Import our TailoredResume type
from resume_tailor import TailoredResume

logger = logging.getLogger(__name__)

# Layout constants (in mm)
PAGE_WIDTH = 210      # A4 width
MARGIN_LEFT = 15
MARGIN_RIGHT = 15
CONTENT_WIDTH = PAGE_WIDTH - MARGIN_LEFT - MARGIN_RIGHT

# Unicode -> ASCII replacements for PDF compatibility
# GPT loves using these characters which Helvetica can't render
UNICODE_REPLACEMENTS = {
    "\u2013": "-",    # en-dash -> hyphen
    "\u2014": "-",    # em-dash -> hyphen
    "\u2018": "'",    # left single quote
    "\u2019": "'",    # right single quote (apostrophe)
    "\u201c": '"',    # left double quote
    "\u201d": '"',    # right double quote
    "\u2022": "-",    # bullet -> hyphen
    "\u2026": "...",  # ellipsis
    "\u00a0": " ",    # non-breaking space
    "\u2009": " ",    # thin space
    "\u200b": "",     # zero-width space
    "\u00b7": "-",    # middle dot
    "\u25cf": "-",    # black circle
    "\u25cb": "-",    # white circle
    "\u2192": "->",   # right arrow
    "\u2190": "<-",   # left arrow
}


def sanitize_text(text: str) -> str:
    """
    Replace Unicode characters with ASCII equivalents for PDF rendering.

    LEARNING NOTE:
    The built-in Helvetica font in fpdf2 only supports Latin-1 characters.
    GPT often generates "smart quotes", em-dashes, and bullet characters
    that crash the PDF generator. This function replaces them with safe
    ASCII equivalents. We also strip any remaining non-Latin-1 chars.
    """
    for unicode_char, ascii_replacement in UNICODE_REPLACEMENTS.items():
        text = text.replace(unicode_char, ascii_replacement)

    # Strip any remaining non-Latin-1 characters (codepoint > 255)
    text = text.encode("latin-1", errors="replace").decode("latin-1")
    return text


class ResumePDF(FPDF):
    """
    Custom PDF class for resume generation.

    LEARNING NOTE:
    We extend FPDF to add helper methods for common resume elements
    like section headers, bullet points, etc. This keeps the main
    generate function clean and readable.
    """

    def __init__(self):
        super().__init__()
        self.set_auto_page_break(auto=True, margin=15)

    def section_header(self, title: str):
        """Draw a section header with a line underneath."""
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(40, 40, 40)
        self.cell(0, 7, sanitize_text(title.upper()), new_x="LMARGIN", new_y="NEXT")

        # Draw a thin line under the header
        y = self.get_y()
        self.set_draw_color(100, 100, 100)
        self.line(MARGIN_LEFT, y, PAGE_WIDTH - MARGIN_RIGHT, y)
        self.ln(3)

    def bullet_point(self, text: str):
        """Write a bullet point with proper indentation and wrapping."""
        self.set_font("Helvetica", "", 9)
        self.set_text_color(60, 60, 60)

        # Calculate bullet indent
        bullet_x = MARGIN_LEFT + 3
        text_x = MARGIN_LEFT + 8
        text_width = CONTENT_WIDTH - 8

        # Write a simple dash as bullet (safe ASCII)
        self.set_x(bullet_x)
        self.cell(5, 4.5, "-")

        # Write the text with wrapping
        self.set_x(text_x)
        self.multi_cell(text_width, 4.5, sanitize_text(text))
        self.ln(1)


def sanitize_filename(text: str) -> str:
    """Remove special characters from a string for safe filenames."""
    return re.sub(r'[^\w\s-]', '', text).strip().replace(' ', '_')


def generate_resume_pdf(resume: TailoredResume, company: str,
                        output_dir: str = "output") -> str:
    """
    Generate a PDF resume from tailored data.

    LEARNING NOTE:
    This function creates a professional-looking PDF step by step:
    1. Header with name and contact info
    2. Professional summary
    3. Skills section (comma-separated)
    4. Experience with bullet points
    5. Education

    Each section uses consistent fonts and spacing for a clean look.

    Args:
        resume: TailoredResume from the AI tailor
        company: Company name (used in the filename)
        output_dir: Directory to save the PDF

    Returns:
        Path to the generated PDF file
    """
    # Ensure output directory exists
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Create the PDF
    pdf = ResumePDF()
    pdf.add_page()
    pdf.set_margins(MARGIN_LEFT, 15, MARGIN_RIGHT)

    # ---- HEADER: Name and Contact Info ----
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(30, 30, 30)
    pdf.cell(0, 10, sanitize_text(resume.name), new_x="LMARGIN", new_y="NEXT", align="C")

    # Contact line
    contact_parts = []
    if resume.email:
        contact_parts.append(resume.email)
    if resume.phone:
        contact_parts.append(resume.phone)
    if resume.linkedin:
        contact_parts.append(resume.linkedin)

    if contact_parts:
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(80, 80, 80)
        contact_line = "  |  ".join(contact_parts)
        pdf.cell(0, 5, sanitize_text(contact_line), new_x="LMARGIN", new_y="NEXT", align="C")

    pdf.ln(5)

    # ---- PROFESSIONAL SUMMARY ----
    if resume.summary:
        pdf.section_header("Professional Summary")
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(60, 60, 60)
        pdf.multi_cell(CONTENT_WIDTH, 4.5, sanitize_text(resume.summary))
        pdf.ln(4)

    # ---- SKILLS ----
    if resume.skills:
        pdf.section_header("Skills")
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(60, 60, 60)
        skills_text = "  |  ".join(resume.skills)
        pdf.multi_cell(CONTENT_WIDTH, 4.5, sanitize_text(skills_text))
        pdf.ln(4)

    # ---- EXPERIENCE ----
    if resume.experience:
        pdf.section_header("Experience")

        for exp in resume.experience:
            # Job title and company on one line
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(40, 40, 40)
            title_company = f"{exp.get('title', '')}  -  {exp.get('company', '')}"
            pdf.cell(0, 5, sanitize_text(title_company), new_x="LMARGIN", new_y="NEXT")

            # Dates
            dates = exp.get("dates", "")
            if dates:
                pdf.set_font("Helvetica", "I", 9)
                pdf.set_text_color(100, 100, 100)
                pdf.cell(0, 4, sanitize_text(dates), new_x="LMARGIN", new_y="NEXT")

            pdf.ln(2)

            # Bullet points
            for bullet in exp.get("bullets", []):
                pdf.bullet_point(bullet)

            pdf.ln(2)

    # ---- EDUCATION ----
    if resume.education:
        pdf.section_header("Education")

        for edu in resume.education:
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(40, 40, 40)
            pdf.cell(0, 5, sanitize_text(edu.get("degree", "")), new_x="LMARGIN", new_y="NEXT")

            school_dates = edu.get("school", "")
            dates = edu.get("dates", "")
            if dates:
                school_dates += f"  |  {dates}"

            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(80, 80, 80)
            pdf.cell(0, 4, sanitize_text(school_dates), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(3)

    # ---- Save the PDF ----
    today = date.today().strftime("%Y-%m-%d")
    safe_company = sanitize_filename(company)
    filename = f"resume_{safe_company}_{today}.pdf"
    filepath = str(Path(output_dir) / filename)

    pdf.output(filepath)
    logger.info(f"Generated PDF: {filepath}")

    return filepath


# ============================================================
# Quick test - run this file directly to test PDF generation
# ============================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Create a sample TailoredResume for testing
    sample = TailoredResume(
        name="John Doe",
        email="john@example.com",
        phone="(555) 123-4567",
        linkedin="linkedin.com/in/johndoe",
        summary=(
            "Results-driven Backend Engineer with 5+ years of experience "
            "building scalable microservices and distributed systems. "
            "Proven track record of reducing latency and improving system reliability."
        ),
        skills=["Python", "AWS", "Docker", "Kubernetes", "PostgreSQL",
                "Redis", "FastAPI", "CI/CD", "Distributed Systems"],
        experience=[
            {
                "title": "Senior Software Engineer",
                "company": "TechCorp",
                "dates": "Jan 2021 - Present",
                "bullets": [
                    "Architected and deployed microservices handling 10K+ requests/sec using Python and FastAPI",
                    "Reduced API latency by 40% through Redis caching and query optimization",
                    "Led a team of 4 engineers building the payments platform on AWS",
                    "Implemented Kubernetes-based deployment pipeline reducing deploy time by 60%",
                ],
            },
            {
                "title": "Software Engineer",
                "company": "StartupXYZ",
                "dates": "Jun 2019 - Dec 2020",
                "bullets": [
                    "Developed REST APIs using Django serving 500K+ daily active users",
                    "Built CI/CD pipelines with GitHub Actions reducing release cycles from weekly to daily",
                ],
            },
        ],
        education=[
            {
                "degree": "B.S. Computer Science",
                "school": "State University",
                "dates": "2015 - 2019",
            }
        ],
        match_score=85,
        tailoring_notes="Emphasized backend and cloud experience to match the role.",
    )

    output_path = generate_resume_pdf(sample, "TestCompany")
    print(f"\nGenerated test PDF at: {output_path}")

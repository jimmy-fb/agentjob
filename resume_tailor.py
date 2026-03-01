"""
AI Resume Tailor
================
Uses OpenAI GPT to customize your resume for each specific job.

HOW IT WORKS:
1. Takes your base resume text + a job description
2. Sends both to GPT with a carefully crafted prompt
3. GPT analyzes the job requirements and tailors your resume
4. Returns structured data (JSON) with resume sections ready for PDF generation

LEARNING NOTES:
- Prompt engineering is KEY here. The prompt tells GPT exactly what to do.
- We use GPT-4o-mini because it's cheap ($0.15/1M input tokens) and fast.
- The response is structured JSON so we can feed it directly to the PDF generator.
- We ask GPT to return a "match_score" (0-100) so you know how well you fit each role.
- The prompt emphasizes: DON'T fabricate experience, just reframe existing experience.
"""

import json
import logging
from dataclasses import dataclass

from openai import OpenAI

logger = logging.getLogger(__name__)


@dataclass
class TailoredResume:
    """Structured output from the AI tailoring process."""
    name: str
    email: str
    phone: str
    linkedin: str
    summary: str                  # Tailored professional summary
    skills: list[str]             # Reordered/highlighted skills
    experience: list[dict]        # List of {title, company, dates, bullets: [str]}
    education: list[dict]         # List of {degree, school, dates}
    match_score: int              # 0-100 how well the resume matches the job
    tailoring_notes: str          # Explanation of what was changed and why


# The system prompt tells GPT its role and constraints
SYSTEM_PROMPT = """You are an expert resume writer and career coach. Your job is to
tailor a candidate's resume for a specific job posting.

CRITICAL RULES:
1. NEVER fabricate or invent experience. Only reframe existing experience.
2. Emphasize skills and achievements that match the job requirements.
3. Reorder bullet points to lead with the most relevant ones.
4. Adjust the professional summary to target this specific role.
5. Include keywords from the job description naturally.
6. Keep it concise - max 1 page worth of content.
7. For presales/solutions engineering roles, emphasize: client-facing experience,
   technical demos, POCs, architecture design, stakeholder communication,
   data & AI platform knowledge, and business outcome delivery.
8. Match the exact job title keywords in the summary when possible.

You must return valid JSON matching this exact schema:
{
    "name": "Full Name",
    "email": "email@example.com",
    "phone": "555-123-4567",
    "linkedin": "linkedin.com/in/profile",
    "summary": "2-3 sentence professional summary tailored to this job",
    "skills": ["Skill 1", "Skill 2", "..."],
    "experience": [
        {
            "title": "Job Title",
            "company": "Company Name",
            "dates": "Jan 2020 - Present",
            "bullets": [
                "Achievement or responsibility relevant to target job",
                "Another bullet point"
            ]
        }
    ],
    "education": [
        {
            "degree": "Degree Name",
            "school": "University Name",
            "dates": "2016 - 2020"
        }
    ],
    "match_score": 75,
    "tailoring_notes": "Brief explanation of what was changed to match this job"
}

Return ONLY the JSON object, no markdown code fences or extra text."""


def tailor_resume(base_resume_text: str, job_title: str, job_company: str,
                  job_description: str, api_key: str,
                  model: str = "gpt-4o-mini", max_tokens: int = 2000) -> TailoredResume:
    """
    Use GPT to tailor a resume for a specific job.

    LEARNING NOTE:
    This is where the magic happens. We send GPT:
    - A system prompt defining its role and output format
    - The user's current resume (extracted from PDF)
    - The target job description
    GPT then restructures and rewords the resume to match the job.

    The key to good results is the prompt - experiment with SYSTEM_PROMPT above!

    Args:
        base_resume_text: Plain text of the original resume
        job_title: Title of the job posting
        job_company: Company name
        job_description: Full job description text
        api_key: OpenAI API key
        model: Which GPT model to use (default: gpt-4o-mini)
        max_tokens: Max response length

    Returns:
        TailoredResume with all sections ready for PDF generation
    """
    logger.info(f"Tailoring resume for: {job_title} at {job_company}")

    # Initialize the OpenAI client
    client = OpenAI(api_key=api_key)

    # Build the user message with resume + job description
    user_message = f"""Here is my current resume:

---BEGIN RESUME---
{base_resume_text}
---END RESUME---

Please tailor this resume for the following job:

Job Title: {job_title}
Company: {job_company}

Job Description:
---BEGIN JOB DESCRIPTION---
{job_description}
---END JOB DESCRIPTION---

Tailor my resume for this specific role. Remember: don't fabricate anything,
just reframe and emphasize my existing experience to match this job."""

    try:
        # Call the OpenAI API
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            max_tokens=max_tokens,
            temperature=0.7,  # Some creativity but not too wild
        )

        # Extract the response text
        raw_response = response.choices[0].message.content.strip()

        # Clean up the response - remove markdown code fences if present
        if raw_response.startswith("```"):
            # Remove ```json and trailing ```
            raw_response = raw_response.split("\n", 1)[1]  # Remove first line
            raw_response = raw_response.rsplit("```", 1)[0]  # Remove last ```
            raw_response = raw_response.strip()

        # Parse the JSON response
        data = json.loads(raw_response)

        # Convert to our dataclass
        tailored = TailoredResume(
            name=data.get("name", ""),
            email=data.get("email", ""),
            phone=data.get("phone", ""),
            linkedin=data.get("linkedin", ""),
            summary=data.get("summary", ""),
            skills=data.get("skills", []),
            experience=data.get("experience", []),
            education=data.get("education", []),
            match_score=data.get("match_score", 0),
            tailoring_notes=data.get("tailoring_notes", ""),
        )

        logger.info(f"  Match score: {tailored.match_score}/100")
        logger.info(f"  Notes: {tailored.tailoring_notes}")

        # Log token usage for cost awareness
        usage = response.usage
        logger.info(
            f"  Tokens used: {usage.prompt_tokens} input + "
            f"{usage.completion_tokens} output = {usage.total_tokens} total"
        )

        return tailored

    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse GPT response as JSON: {e}")
        logger.error(f"Raw response: {raw_response[:500]}")
        raise ValueError(f"GPT returned invalid JSON: {e}")

    except Exception as e:
        logger.error(f"OpenAI API error: {e}")
        raise


# ============================================================
# Quick test - run this file directly to test tailoring
# ============================================================
if __name__ == "__main__":
    import os
    logging.basicConfig(level=logging.INFO)

    # You need an API key to test this
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Set OPENAI_API_KEY environment variable to test")
        exit(1)

    # Test with dummy data
    sample_resume = """
    John Doe
    Software Engineer | john@example.com | (555) 123-4567

    EXPERIENCE:
    Senior Software Engineer at TechCorp (2021-Present)
    - Built microservices using Python and FastAPI
    - Reduced API latency by 40% through caching strategies
    - Led a team of 4 engineers on the payments platform

    Software Engineer at StartupXYZ (2019-2021)
    - Developed REST APIs using Django
    - Implemented CI/CD pipelines with GitHub Actions

    SKILLS: Python, JavaScript, AWS, Docker, PostgreSQL, Redis
    EDUCATION: B.S. Computer Science, State University (2019)
    """

    sample_job = """
    We are looking for a Backend Engineer to join our team.
    Requirements:
    - 3+ years of experience with Python
    - Experience with cloud services (AWS preferred)
    - Strong understanding of distributed systems
    - Experience with containerization (Docker, Kubernetes)
    """

    result = tailor_resume(
        base_resume_text=sample_resume,
        job_title="Backend Engineer",
        job_company="CloudTech Inc",
        job_description=sample_job,
        api_key=api_key,
    )

    print(f"\nMatch Score: {result.match_score}/100")
    print(f"Summary: {result.summary}")
    print(f"Skills: {', '.join(result.skills)}")
    print(f"Notes: {result.tailoring_notes}")

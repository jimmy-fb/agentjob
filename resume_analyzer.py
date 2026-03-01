"""
Resume Analyzer
===============
Uses GPT to extract job search queries directly from your resume.

HOW IT WORKS:
1. Takes your parsed resume text
2. Sends it to GPT asking: "What roles should this person search for?"
3. GPT analyzes your job titles, skills, and experience
4. Returns a list of LinkedIn search queries tailored to YOUR background

LEARNING NOTES:
- This makes the agent truly "smart" - it reads YOUR resume to decide
  what to search for, instead of relying on hardcoded keywords.
- We ask GPT for both job titles AND relevant skill combinations.
- The queries are designed to work well with LinkedIn's search.
- We cache the result since your resume doesn't change between runs.
"""

import json
import logging

from openai import OpenAI

logger = logging.getLogger(__name__)

# Cache so we don't call GPT every time
_query_cache: list[dict] | None = None

SYSTEM_PROMPT = """You are a career advisor. Analyze the resume below and generate
LinkedIn job search queries that match this person's experience level and skills.

Rules:
1. Extract the person's ACTUAL job titles and core skill areas from the resume.
2. Generate 4-6 search queries that would find relevant jobs on LinkedIn.
3. Each query should be 2-4 words (LinkedIn search works best with short queries).
4. Include a mix of: exact role matches, adjacent roles, and skill-based searches.
5. Focus on the person's most recent and senior roles.
6. DO NOT generate generic queries like "Software Engineer" unless that's their actual title.

Return ONLY a JSON array of objects, no markdown fences:
[
    {"keywords": "Solutions Engineer Data", "priority": 1},
    {"keywords": "Pre Sales Engineer", "priority": 2},
    {"keywords": "Technical Account Manager", "priority": 3}
]

priority 1 = best match for their experience, 2 = good match, 3 = stretch role"""


def extract_search_queries(resume_text: str, api_key: str,
                           model: str = "gpt-4o-mini",
                           locations: list[str] = None) -> list[dict]:
    """
    Use GPT to extract job search queries from a resume, then expand
    across multiple locations.

    LEARNING NOTE:
    Instead of you manually typing search keywords in config.yaml,
    this function reads your resume and figures out what to search for.
    It looks at your job titles, skills, and experience to generate
    targeted LinkedIn search queries.

    We then multiply each query across all target locations so you
    get results from India, Remote, US, Singapore, etc.

    Args:
        resume_text: Plain text from the parsed resume
        api_key: OpenAI API key
        model: GPT model to use
        locations: List of locations to search in (e.g., ["India", "Remote"])

    Returns:
        List of dicts with 'keywords' and 'location' keys,
        ready to plug into the scraper config.
    """
    if locations is None:
        locations = ["India"]

    global _query_cache
    if _query_cache is not None:
        logger.info("Using cached search queries from resume analysis")
        return _query_cache

    logger.info("Analyzing resume to generate search queries...")

    client = OpenAI(api_key=api_key)

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Here is my resume:\n\n{resume_text}"},
            ],
            max_tokens=500,
            temperature=0.3,  # Low temp for consistent, focused results
        )

        raw = response.choices[0].message.content.strip()

        # Clean markdown fences if present
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1]
            raw = raw.rsplit("```", 1)[0].strip()

        queries_data = json.loads(raw)

        # Sort by priority and build the search config format
        queries_data.sort(key=lambda x: x.get("priority", 99))

        # Expand each keyword query across all target locations
        queries = []
        for q in queries_data:
            for loc in locations:
                queries.append({
                    "keywords": q["keywords"],
                    "location": loc,
                })

        logger.info(f"Generated {len(queries_data)} keyword queries x {len(locations)} locations = {len(queries)} total searches:")
        for q in queries_data:
            logger.info(f"  - {q['keywords']} (priority {q.get('priority', '?')})")
        logger.info(f"  Locations: {', '.join(locations)}")

        usage = response.usage
        logger.info(f"  Tokens used: {usage.total_tokens}")

        _query_cache = queries
        return queries

    except Exception as e:
        logger.error(f"Failed to analyze resume: {e}")
        return []


def clear_cache():
    """Clear the query cache."""
    global _query_cache
    _query_cache = None


# ============================================================
# Quick test - run this file directly
# ============================================================
if __name__ == "__main__":
    import os
    logging.basicConfig(level=logging.INFO)

    from resume_parser import parse_resume

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        from dotenv import load_dotenv
        load_dotenv()
        api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        print("Set OPENAI_API_KEY to test")
        exit(1)

    text = parse_resume("base_resume.pdf")
    queries = extract_search_queries(text, api_key)

    print(f"\nGenerated {len(queries)} queries:")
    for q in queries:
        print(f"  {q['keywords']} ({q['location']})")

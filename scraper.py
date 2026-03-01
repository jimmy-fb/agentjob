"""
LinkedIn Job Scraper
====================
Scrapes LinkedIn's guest job search API (no login required).

HOW IT WORKS:
1. Sends a GET request to LinkedIn's guest job listing endpoint
2. Parses the returned HTML to extract job cards (title, company, location, URL)
3. For each job, fetches the full job description from a separate endpoint
4. Returns a list of Job objects with all the details

LEARNING NOTES:
- LinkedIn's guest API returns HTML, not JSON - we parse it with BeautifulSoup
- We add delays between requests to avoid being rate-limited
- The job ID is extracted from the URL and used to fetch full descriptions
- This approach doesn't require LinkedIn login or API keys
"""

import time
import logging
import re
from dataclasses import dataclass, field
from urllib.parse import quote_plus

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

# LinkedIn experience level codes (used in URL params)
EXPERIENCE_LEVELS = {
    "internship": "1",
    "entry_level": "2",
    "associate": "3",
    "mid_senior": "4",
    "director": "5",
    "executive": "6",
}

# LinkedIn job type codes
JOB_TYPES = {
    "full_time": "F",
    "part_time": "P",
    "contract": "C",
    "temporary": "T",
    "internship": "I",
}

# LinkedIn remote filter codes
REMOTE_FILTERS = {
    "on_site": "1",
    "remote": "2",
    "hybrid": "3",
}


@dataclass
class Job:
    """Represents a single job listing scraped from LinkedIn."""
    title: str
    company: str
    location: str
    url: str
    job_id: str
    description: str = ""
    # We'll store keywords extracted from the description later
    keywords: list = field(default_factory=list)


def build_search_url(keywords: str, location: str, start: int = 0,
                     experience_level: str = None, job_type: str = None,
                     remote: str = None) -> str:
    """
    Build the LinkedIn guest job search URL with query parameters.

    LEARNING NOTE:
    LinkedIn's guest API accepts these URL parameters:
    - keywords: search terms (URL-encoded)
    - location: city/state/country
    - start: pagination offset (0, 25, 50, ...)
    - f_E: experience level filter
    - f_JT: job type filter
    - f_WT: remote/on-site filter
    """
    base_url = "https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search"

    params = {
        "keywords": keywords,
        "location": location,
        "start": str(start),
    }

    # Add optional filters
    if experience_level and experience_level in EXPERIENCE_LEVELS:
        params["f_E"] = EXPERIENCE_LEVELS[experience_level]

    if job_type and job_type in JOB_TYPES:
        params["f_JT"] = JOB_TYPES[job_type]

    if remote and remote in REMOTE_FILTERS:
        params["f_WT"] = REMOTE_FILTERS[remote]

    # Build query string manually to avoid double-encoding
    query_parts = [f"{k}={quote_plus(str(v))}" for k, v in params.items()]
    return f"{base_url}?{'&'.join(query_parts)}"


def parse_job_cards(html: str) -> list[Job]:
    """
    Parse job listing cards from LinkedIn's search results HTML.

    LEARNING NOTE:
    Each job card in LinkedIn's guest API response is a <li> element
    containing a base-card div. We extract:
    - Title from <h3 class="base-search-card__title">
    - Company from <h4 class="base-search-card__subtitle">
    - Location from <span class="job-search-card__location">
    - URL from the <a> tag's href attribute
    - Job ID from the data-entity-urn attribute
    """
    soup = BeautifulSoup(html, "html.parser")
    jobs = []

    # Each job listing is in a <li> tag
    job_cards = soup.find_all("li")

    for card in job_cards:
        try:
            # Extract title
            title_tag = card.find("h3", class_="base-search-card__title")
            if not title_tag:
                continue
            title = title_tag.get_text(strip=True)

            # Extract company name
            company_tag = card.find("h4", class_="base-search-card__subtitle")
            company = company_tag.get_text(strip=True) if company_tag else "Unknown"

            # Extract location
            location_tag = card.find("span", class_="job-search-card__location")
            location = location_tag.get_text(strip=True) if location_tag else "Unknown"

            # Extract job URL
            link_tag = card.find("a", class_="base-card__full-link")
            url = link_tag["href"].split("?")[0] if link_tag else ""

            # Extract job ID from URL
            # URL format: /view/software-developer-1-at-oracle-4375909337
            # The numeric ID is at the very end of the path
            job_id_match = re.search(r"-(\d+)$", url) or re.search(r"/view/(\d+)", url)
            job_id = job_id_match.group(1) if job_id_match else ""

            if title and job_id:
                jobs.append(Job(
                    title=title,
                    company=company,
                    location=location,
                    url=url,
                    job_id=job_id,
                ))

        except (AttributeError, KeyError) as e:
            logger.warning(f"Failed to parse a job card: {e}")
            continue

    return jobs


def fetch_job_description(job_id: str) -> str:
    """
    Fetch the full job description for a specific job ID.

    LEARNING NOTE:
    LinkedIn has a separate endpoint for individual job postings.
    It returns HTML which we parse to extract the description text.
    The description is inside a <div class="show-more-less-html__markup">.
    """
    url = f"https://www.linkedin.com/jobs-guest/jobs/api/jobPosting/{job_id}"

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        # The job description is in this specific div
        desc_div = soup.find("div", class_="show-more-less-html__markup")
        if desc_div:
            return desc_div.get_text(separator="\n", strip=True)

        # Fallback: try to get any description content
        desc_section = soup.find("div", class_="description__text")
        if desc_section:
            return desc_section.get_text(separator="\n", strip=True)

        return ""

    except requests.RequestException as e:
        logger.warning(f"Failed to fetch description for job {job_id}: {e}")
        return ""


def scrape_jobs(config: dict) -> list[Job]:
    """
    Main scraping function - searches LinkedIn and returns jobs with descriptions.

    LEARNING NOTE:
    This is the function you call from main.py. It:
    1. Reads search queries from config
    2. Builds search URLs for each query
    3. Fetches and parses job listings
    4. Fetches full descriptions for each job
    5. Returns deduplicated results

    Args:
        config: The 'search' section of config.yaml

    Returns:
        List of Job objects with titles, companies, and full descriptions
    """
    all_jobs = []
    seen_ids = set()  # Track job IDs to avoid duplicates across queries

    queries = config.get("queries", [])
    max_jobs = config.get("max_jobs_per_query", 10)
    experience = config.get("experience_level")
    job_type = config.get("job_type")
    remote = config.get("remote")

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    for query in queries:
        keywords = query.get("keywords", "")
        location = query.get("location", "")

        logger.info(f"Searching for '{keywords}' in '{location}'...")

        # Build the search URL
        url = build_search_url(
            keywords=keywords,
            location=location,
            experience_level=experience,
            job_type=job_type,
            remote=remote,
        )

        try:
            # Fetch the search results page
            response = requests.get(url, headers=headers, timeout=15)
            response.raise_for_status()

            # Parse job cards from HTML
            jobs = parse_job_cards(response.text)
            logger.info(f"Found {len(jobs)} jobs for '{keywords}'")

            # Limit to max_jobs
            jobs = jobs[:max_jobs]

            # Fetch full descriptions for each job
            for job in jobs:
                if job.job_id in seen_ids:
                    continue  # Skip duplicates

                seen_ids.add(job.job_id)

                logger.info(f"  Fetching description for: {job.title} at {job.company}")
                job.description = fetch_job_description(job.job_id)

                # Be respectful - wait between requests
                time.sleep(2)

                all_jobs.append(job)

        except requests.RequestException as e:
            logger.error(f"Failed to search for '{keywords}': {e}")
            continue

        # Wait between different search queries
        time.sleep(3)

    logger.info(f"Total unique jobs found: {len(all_jobs)}")
    return all_jobs


# ============================================================
# Quick test - run this file directly to test scraping
# ============================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Test with a simple search
    test_config = {
        "queries": [
            {"keywords": "Software Engineer", "location": "United States"}
        ],
        "max_jobs_per_query": 3,
        "experience_level": "mid_senior",
        "remote": "remote",
    }

    jobs = scrape_jobs(test_config)
    for job in jobs:
        print(f"\n{'='*60}")
        print(f"Title:    {job.title}")
        print(f"Company:  {job.company}")
        print(f"Location: {job.location}")
        print(f"URL:      {job.url}")
        print(f"Description preview: {job.description[:200]}...")

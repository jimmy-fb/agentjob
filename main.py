"""
AI Job Agent - Main Orchestrator
=================================
This is the entry point. It ties all the pieces together:
  Scrape LinkedIn -> Parse Resume -> Tailor with AI -> Generate PDFs -> Send Email

USAGE:
  python main.py              # Run once (good for testing)
  python main.py --schedule   # Run daily at the time set in config.yaml

HOW IT WORKS:
1. Loads your configuration (config.yaml) and secrets (.env)
2. Scrapes LinkedIn for jobs matching your search criteria
3. Parses your base resume PDF into text
4. For each job found:
   a. Sends your resume + job description to GPT
   b. GPT tailors the resume for that specific job
   c. Generates a new PDF with the tailored content
5. Sends you an email with a summary table + all tailored PDFs attached
6. If --schedule is used, repeats daily at the configured time

LEARNING NOTES:
- This file is the "glue" that connects all the modules
- Each module (scraper, parser, tailor, pdf, email) can be tested independently
- argparse handles command-line arguments (--schedule flag)
- The schedule library runs the pipeline on a timer (like a lightweight cron)
- All config is externalized to config.yaml and .env (no hardcoded values)
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import schedule
import yaml
from dotenv import load_dotenv

from scraper import scrape_jobs
from resume_parser import parse_resume
from resume_analyzer import extract_search_queries
from resume_tailor import tailor_resume
from pdf_generator import generate_resume_pdf
from email_sender import send_email, save_local_report

# ============================================================
# Setup logging - so you can see what's happening at each step
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("agentjob")


def load_config(config_path: str = "config.yaml") -> dict:
    """
    Load the YAML configuration file.

    LEARNING NOTE:
    YAML is a human-friendly format for configuration. It's easier
    to read/write than JSON. PyYAML's safe_load() parses it into
    a Python dictionary.
    """
    config_file = Path(config_path)
    if not config_file.exists():
        logger.error(f"Config file not found: {config_path}")
        logger.error("Copy config.yaml.example to config.yaml and edit it.")
        sys.exit(1)

    with open(config_file) as f:
        config = yaml.safe_load(f)

    logger.info(f"Loaded config from {config_path}")
    return config


def validate_env_vars(use_email: bool = False):
    """
    Check that required environment variables are set.

    LEARNING NOTE:
    We validate upfront so the pipeline doesn't fail halfway through.
    In local mode, we only need OPENAI_API_KEY (no email creds needed).
    In email mode, we also check for SMTP credentials.
    """
    required = {
        "OPENAI_API_KEY": "OpenAI API key for resume tailoring",
    }

    # Only require email vars if sending real emails
    if use_email:
        required.update({
            "EMAIL_ADDRESS": "Sender email address",
            "EMAIL_PASSWORD": "Email password or App Password",
            "EMAIL_RECIPIENT": "Recipient email address",
        })

    missing = []
    for var, description in required.items():
        if not os.getenv(var):
            missing.append(f"  {var} - {description}")

    if missing:
        logger.error("Missing required environment variables:")
        for m in missing:
            logger.error(m)
        logger.error("\nCopy .env.example to .env and fill in your values.")
        sys.exit(1)


def run_pipeline(config: dict, use_email: bool = False):
    """
    Execute the full job scanning + resume tailoring pipeline.

    LEARNING NOTE:
    This is the core function. It runs the complete pipeline:
    1. Parse your resume
    2. Use AI to extract search queries FROM your resume
    3. Scrape LinkedIn using those queries
    4. For each job: tailor resume + generate PDF
    5. Save local report (or send email)

    The key insight: your resume drives the search, not hardcoded keywords.
    """
    logger.info("=" * 60)
    logger.info("Starting AI Job Agent pipeline")
    logger.info("=" * 60)

    ai_config = config.get("ai", {})
    api_key = os.getenv("OPENAI_API_KEY")
    model = ai_config.get("model", "gpt-4o-mini")
    max_tokens = ai_config.get("max_tokens", 2000)

    # ---- Step 1: Parse the base resume ----
    logger.info("\n[STEP 1/5] Parsing your base resume...")
    resume_path = config.get("resume_path", "base_resume.pdf")
    try:
        base_resume_text = parse_resume(resume_path)
    except (FileNotFoundError, ValueError) as e:
        logger.error(f"Resume error: {e}")
        return

    # ---- Step 2: Extract search queries from resume ----
    logger.info("\n[STEP 2/5] Analyzing resume to generate search queries...")
    search_config = config["search"]
    locations = search_config.get("locations", ["India"])

    # Use AI to figure out what to search for based on YOUR resume
    auto_queries = extract_search_queries(
        resume_text=base_resume_text,
        api_key=api_key,
        model=model,
        locations=locations,
    )

    if auto_queries:
        # Replace config queries with AI-generated ones
        search_config = dict(search_config)  # Don't mutate original
        search_config["queries"] = auto_queries
        logger.info(f"Using {len(auto_queries)} AI-generated search queries")
    else:
        logger.warning("AI query extraction failed, falling back to config.yaml queries")

    # ---- Step 3: Scrape LinkedIn for jobs ----
    logger.info("\n[STEP 3/5] Scraping LinkedIn for jobs...")
    jobs = scrape_jobs(search_config)

    if not jobs:
        logger.warning("No jobs found. Check your search criteria.")
        return

    # Deduplicate by title + company (LinkedIn often lists same job in multiple locations)
    seen = set()
    unique_jobs = []
    for job in jobs:
        key = (job.title.lower(), job.company.lower())
        if key not in seen:
            seen.add(key)
            unique_jobs.append(job)
    if len(unique_jobs) < len(jobs):
        logger.info(f"Removed {len(jobs) - len(unique_jobs)} duplicate listings")
    jobs = unique_jobs

    logger.info(f"Found {len(jobs)} unique jobs to process")

    # ---- Step 4: Tailor resume for each job ----
    logger.info("\n[STEP 4/5] Tailoring resumes with AI...")

    # This list collects results for the report
    jobs_data = []

    for i, job in enumerate(jobs, 1):
        logger.info(f"\n  Processing job {i}/{len(jobs)}: {job.title} at {job.company}")

        if not job.description:
            logger.warning(f"  Skipping - no job description available")
            continue

        try:
            # Tailor the resume using GPT
            tailored = tailor_resume(
                base_resume_text=base_resume_text,
                job_title=job.title,
                job_company=job.company,
                job_description=job.description,
                api_key=api_key,
                model=model,
                max_tokens=max_tokens,
            )

            # Generate a PDF from the tailored resume
            pdf_path = generate_resume_pdf(
                resume=tailored,
                company=job.company,
            )

            # Collect data for the email summary
            jobs_data.append({
                "title": job.title,
                "company": job.company,
                "url": job.url,
                "match_score": tailored.match_score,
                "tailoring_notes": tailored.tailoring_notes,
                "pdf_path": pdf_path,
            })

            logger.info(f"  Done! Match score: {tailored.match_score}/100")

        except Exception as e:
            logger.error(f"  Failed to process job: {e}")
            continue

    if not jobs_data:
        logger.warning("No jobs were successfully processed.")
        return

    # ---- Step 5: Output the report ----
    if use_email:
        logger.info(f"\n[STEP 5/5] Sending email summary ({len(jobs_data)} jobs)...")
        success = send_email(
            recipient=os.getenv("EMAIL_RECIPIENT"),
            jobs_data=jobs_data,
            smtp_host=os.getenv("SMTP_HOST", "smtp.gmail.com"),
            smtp_port=int(os.getenv("SMTP_PORT", "587")),
            sender_email=os.getenv("EMAIL_ADDRESS"),
            sender_password=os.getenv("EMAIL_PASSWORD"),
        )
        if success:
            logger.info("\nPipeline complete! Check your email.")
        else:
            logger.error("\nPipeline finished but email failed to send.")
            logger.info("Tailored resumes are still saved in the output/ directory.")
    else:
        logger.info(f"\n[STEP 5/5] Saving local report ({len(jobs_data)} jobs)...")
        report_path = save_local_report(jobs_data)
        logger.info(f"\nPipeline complete! Report opened in browser.")
        logger.info(f"Report: {report_path}")

    # Print summary to console
    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    for jd in jobs_data:
        logger.info(f"  [{jd['match_score']:3d}%] {jd['title']} at {jd['company']}")
    logger.info("=" * 60)


def main():
    """
    Entry point - handles CLI arguments and runs the pipeline.

    LEARNING NOTE:
    argparse is Python's built-in CLI argument parser. We use it to
    support two modes:
    - No args: run the pipeline once (good for testing)
    - --schedule: run daily at the configured time
    """
    parser = argparse.ArgumentParser(
        description="AI Job Agent - Scan LinkedIn, tailor resumes, get daily report",
    )
    parser.add_argument(
        "--schedule",
        action="store_true",
        help="Run on a daily schedule instead of once",
    )
    parser.add_argument(
        "--email",
        action="store_true",
        help="Send report via email instead of saving locally (requires SMTP credentials in .env)",
    )
    args = parser.parse_args()

    # Load environment variables from .env file
    load_dotenv()

    # Validate env vars (only check email creds if --email is used)
    validate_env_vars(use_email=args.email)

    # Load configuration
    config = load_config()

    if args.schedule:
        # ---- Scheduled mode: run daily ----
        run_time = config.get("schedule", {}).get("run_at", "18:00")
        logger.info(f"Scheduling daily run at {run_time}")
        logger.info("Press Ctrl+C to stop\n")

        schedule.every().day.at(run_time).do(run_pipeline, config, args.email)

        # Also run immediately on first start
        run_pipeline(config, use_email=args.email)

        # Keep running and check schedule
        while True:
            schedule.run_pending()
            time.sleep(60)  # Check every minute
    else:
        # ---- Single run mode ----
        run_pipeline(config, use_email=args.email)


if __name__ == "__main__":
    main()

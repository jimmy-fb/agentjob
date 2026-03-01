"""
AI Job Agent - Web UI
=====================
Flask web application with a 4-step wizard:
  Step 1: Upload your resume PDF
  Step 2: Review extracted skills/roles, pick locations, edit AI prompt
  Step 3: Browse scraped jobs, SELECT which ones to apply for
  Step 4: Tailor resumes ONLY for selected jobs (saves GPT tokens!)

LEARNING NOTES:
- The key optimization: scraping is FREE (no API cost), but tailoring uses
  GPT tokens. So we scrape first, let you pick jobs, then only tailor the
  ones you actually want. This saves ~80% of token costs.
- Flask runs the long tasks in background threads so the UI stays responsive
- SSE (Server-Sent Events) streams real-time progress to the browser
"""

import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory, render_template, Response

from resume_parser import parse_resume
from resume_tailor import tailor_resume
from pdf_generator import generate_resume_pdf
from scraper import scrape_jobs

# Load env vars
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("webui")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10MB max upload

UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("output")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Session state
state = {
    "resume_path": None,
    "resume_text": None,
    "skills": [],
    "roles": [],
    "custom_prompt": "",
    "scraped_jobs": [],          # Raw jobs from LinkedIn (no GPT cost)
    "scrape_status": "idle",     # idle, running, done, error
    "scrape_progress": [],
    "tailor_status": "idle",     # idle, running, done, error
    "tailor_progress": [],
    "tailor_results": [],        # Final tailored results with PDFs
}


# ============================================================
# Helper: Extract skills and roles from resume using GPT
# ============================================================
def extract_skills_and_roles(resume_text: str, api_key: str) -> dict:
    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": """Analyze this resume and extract:
1. ALL technical and professional skills mentioned
2. Job roles/titles this person is qualified for (based on their experience)
3. A tailored prompt that describes this person's ideal job search

Return JSON only, no markdown fences:
{
    "skills": ["Python", "AWS", "Machine Learning", ...],
    "roles": ["Solutions Engineer", "Pre-Sales Engineer", "Data Architect", ...],
    "suggested_prompt": "I am a [role] with [X] years of experience in [domain]. I specialize in [key skills]. I'm looking for roles where I can [what they want to do]. Prioritize my experience with [strongest areas] when tailoring my resume."
}"""},
            {"role": "user", "content": resume_text},
        ],
        max_tokens=1000,
        temperature=0.3,
    )

    raw = response.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1]
        raw = raw.rsplit("```", 1)[0].strip()
    return json.loads(raw)


# ============================================================
# Phase 1: Scrape jobs (FREE - no GPT tokens)
# ============================================================
def scrape_jobs_background(roles, locations):
    """Scrape LinkedIn for jobs. This costs ZERO GPT tokens."""
    state["scrape_status"] = "running"
    state["scrape_progress"] = []
    state["scraped_jobs"] = []

    def log(msg):
        state["scrape_progress"].append(msg)
        logger.info(msg)

    try:
        queries = []
        for role in roles:
            for loc in locations:
                queries.append({"keywords": role, "location": loc})

        log(f"Searching {len(queries)} queries ({len(roles)} roles x {len(locations)} locations)")

        search_config = {
            "queries": queries,
            "max_jobs_per_query": 5,
            "experience_level": "mid_senior",
            "job_type": "full_time",
            "remote": "",
        }

        log("Scraping LinkedIn (no GPT tokens used)...")
        jobs = scrape_jobs(search_config)

        if not jobs:
            log("No jobs found. Try different roles or locations.")
            state["scrape_status"] = "done"
            return

        # Deduplicate
        seen = set()
        unique = []
        for job in jobs:
            key = (job.title.lower(), job.company.lower())
            if key not in seen:
                seen.add(key)
                unique.append(job)
        jobs = unique

        # Convert to dicts for JSON serialization
        jobs_list = []
        for i, job in enumerate(jobs):
            jobs_list.append({
                "id": i,
                "title": job.title,
                "company": job.company,
                "location": job.location,
                "url": job.url,
                "has_description": bool(job.description),
                "description_preview": (job.description[:200] + "...") if job.description else "",
                "description": job.description,  # Full desc stored but not sent to frontend
            })

        state["scraped_jobs"] = jobs_list
        log(f"Found {len(jobs_list)} unique jobs. Select which ones to apply for!")
        state["scrape_status"] = "done"

    except Exception as e:
        log(f"Scrape error: {e}")
        state["scrape_status"] = "error"


# ============================================================
# Phase 2: Tailor resumes ONLY for selected jobs (uses GPT)
# ============================================================
def tailor_selected_background(selected_ids):
    """Tailor resumes only for user-selected jobs. This is where GPT tokens are spent."""
    state["tailor_status"] = "running"
    state["tailor_progress"] = []
    state["tailor_results"] = []

    def log(msg):
        state["tailor_progress"].append(msg)
        logger.info(msg)

    try:
        api_key = os.getenv("OPENAI_API_KEY")
        resume_text = state["resume_text"]
        custom_prompt = state.get("custom_prompt", "")

        # Get selected jobs
        all_jobs = state["scraped_jobs"]
        selected = [j for j in all_jobs if j["id"] in selected_ids]

        log(f"Tailoring resumes for {len(selected)} selected jobs (using GPT tokens)")
        results = []

        for i, job in enumerate(selected):
            if not job.get("description"):
                log(f"  Skipping {job['title']} at {job['company']} - no description")
                continue

            log(f"  [{i+1}/{len(selected)}] {job['title']} at {job['company']}")

            try:
                desc = job["description"]
                if custom_prompt:
                    desc += f"\n\nAdditional context from user: {custom_prompt}"

                tailored = tailor_resume(
                    base_resume_text=resume_text,
                    job_title=job["title"],
                    job_company=job["company"],
                    job_description=desc,
                    api_key=api_key,
                    model="gpt-4o-mini",
                    max_tokens=2000,
                )

                pdf_path = generate_resume_pdf(
                    resume=tailored,
                    company=job["company"],
                    output_dir="output",
                )

                results.append({
                    "title": job["title"],
                    "company": job["company"],
                    "location": job["location"],
                    "url": job["url"],
                    "match_score": tailored.match_score,
                    "tailoring_notes": tailored.tailoring_notes,
                    "pdf_path": pdf_path,
                    "pdf_filename": Path(pdf_path).name,
                })

                log(f"    Score: {tailored.match_score}% - PDF ready")

            except Exception as e:
                log(f"    Error: {e}")
                continue

        results.sort(key=lambda x: x["match_score"], reverse=True)
        state["tailor_results"] = results
        log(f"\nDone! {len(results)} tailored resumes ready to download")
        state["tailor_status"] = "done"

    except Exception as e:
        log(f"Tailor error: {e}")
        state["tailor_status"] = "error"


# ============================================================
# Routes
# ============================================================

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload_resume():
    if "resume" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["resume"]
    if not file.filename.endswith(".pdf"):
        return jsonify({"error": "Only PDF files are supported"}), 400

    filename = f"resume_{uuid.uuid4().hex[:8]}.pdf"
    filepath = str(UPLOAD_DIR / filename)
    file.save(filepath)

    try:
        resume_text = parse_resume(filepath)
        state["resume_path"] = filepath
        state["resume_text"] = resume_text

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return jsonify({"error": "OPENAI_API_KEY not configured in .env"}), 500

        extracted = extract_skills_and_roles(resume_text, api_key)
        state["skills"] = extracted.get("skills", [])
        state["roles"] = extracted.get("roles", [])
        state["custom_prompt"] = extracted.get("suggested_prompt", "")

        return jsonify({
            "success": True,
            "skills": state["skills"],
            "roles": state["roles"],
            "suggested_prompt": state["custom_prompt"],
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/scrape", methods=["POST"])
def start_scrape():
    """Phase 1: Scrape jobs (free, no GPT). Returns immediately, runs in background."""
    if state["scrape_status"] == "running":
        return jsonify({"error": "Already scraping"}), 400

    data = request.json
    roles = data.get("roles", [])
    locations = data.get("locations", ["India", "Remote"])
    state["custom_prompt"] = data.get("custom_prompt", "")

    if not roles:
        return jsonify({"error": "Select at least one role"}), 400

    thread = threading.Thread(target=scrape_jobs_background, args=(roles, locations), daemon=True)
    thread.start()
    return jsonify({"success": True})


@app.route("/api/scrape/stream")
def stream_scrape():
    """SSE stream for scrape progress."""
    def generate():
        last = 0
        while True:
            progress = state["scrape_progress"]
            if len(progress) > last:
                for msg in progress[last:]:
                    yield f"data: {json.dumps({'type': 'log', 'message': msg})}\n\n"
                last = len(progress)

            if state["scrape_status"] in ("done", "error"):
                # Send jobs list (without full descriptions to keep payload small)
                jobs_for_ui = []
                for j in state["scraped_jobs"]:
                    jobs_for_ui.append({
                        "id": j["id"],
                        "title": j["title"],
                        "company": j["company"],
                        "location": j["location"],
                        "url": j["url"],
                        "has_description": j["has_description"],
                        "description_preview": j["description_preview"],
                    })
                yield f"data: {json.dumps({'type': 'complete', 'status': state['scrape_status'], 'jobs': jobs_for_ui})}\n\n"
                break
            time.sleep(0.5)

    return Response(generate(), mimetype="text/event-stream")


@app.route("/api/tailor", methods=["POST"])
def start_tailor():
    """Phase 2: Tailor resumes for selected jobs (uses GPT tokens)."""
    if state["tailor_status"] == "running":
        return jsonify({"error": "Already tailoring"}), 400

    data = request.json
    selected_ids = data.get("selected_ids", [])

    if not selected_ids:
        return jsonify({"error": "Select at least one job"}), 400

    thread = threading.Thread(target=tailor_selected_background, args=(selected_ids,), daemon=True)
    thread.start()
    return jsonify({"success": True})


@app.route("/api/tailor/stream")
def stream_tailor():
    """SSE stream for tailor progress."""
    def generate():
        last = 0
        while True:
            progress = state["tailor_progress"]
            if len(progress) > last:
                for msg in progress[last:]:
                    yield f"data: {json.dumps({'type': 'log', 'message': msg})}\n\n"
                last = len(progress)

            if state["tailor_status"] in ("done", "error"):
                yield f"data: {json.dumps({'type': 'complete', 'status': state['tailor_status'], 'results': state['tailor_results']})}\n\n"
                break
            time.sleep(0.5)

    return Response(generate(), mimetype="text/event-stream")


@app.route("/api/download/<filename>")
def download_pdf(filename):
    return send_from_directory("output", filename, as_attachment=True)


@app.route("/api/reset", methods=["POST"])
def reset():
    state.update({
        "resume_path": None, "resume_text": None,
        "skills": [], "roles": [], "custom_prompt": "",
        "scraped_jobs": [], "scrape_status": "idle", "scrape_progress": [],
        "tailor_status": "idle", "tailor_progress": [], "tailor_results": [],
    })
    return jsonify({"success": True})


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("  AI Job Agent - Web UI")
    print("  Open http://localhost:5050")
    print("=" * 50 + "\n")
    app.run(debug=True, port=5050)

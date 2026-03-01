# AI Job Agent

An AI-powered tool that scans LinkedIn for job postings, tailors your resume for each role using OpenAI GPT, and generates ready-to-submit PDFs. Built as a learning exercise to understand web scraping, AI APIs, and full-stack Python development.

## How It Works

```
Upload Resume --> AI Extracts Skills/Roles --> Scrape LinkedIn (FREE)
                                                     |
                                              Select Jobs You Want
                                                     |
                                         Tailor Resume with GPT (per job)
                                                     |
                                           Download Tailored PDFs
```

**The key optimization:** LinkedIn scraping costs zero API tokens. GPT resume tailoring costs tokens. So we scrape first, let you pick which jobs to apply for, then only tailor those -- saving ~80% of token costs.

## Features

- **Web UI** (Flask) -- 4-step wizard: Upload -> Configure -> Select Jobs -> Download PDFs
- **CLI mode** -- `python main.py` for automated pipeline with local HTML report
- **Smart search** -- AI analyzes your resume to generate LinkedIn search queries
- **Resume tailoring** -- GPT rewrites your resume to match each job description
- **Match scoring** -- Each tailored resume gets a 0-100 match score
- **PDF generation** -- Clean, professional PDFs ready to submit
- **Multi-location** -- Search across India, Remote, Singapore, US, etc.
- **Real-time progress** -- SSE streaming shows scraping/tailoring progress live

## Project Structure

```
agentjob/
├── app.py               # Flask web UI (4-step wizard)
├── main.py              # CLI orchestrator (run once or scheduled)
├── scraper.py           # LinkedIn guest API scraper
├── resume_parser.py     # PDF text extraction (pdfplumber)
├── resume_analyzer.py   # AI-powered search query generation
├── resume_tailor.py     # GPT resume tailoring engine
├── pdf_generator.py     # Tailored PDF generation (fpdf2)
├── email_sender.py      # Email/local HTML report
├── config.yaml          # Search criteria configuration
├── requirements.txt     # Python dependencies
├── templates/
│   └── index.html       # Web UI frontend
├── static/
│   └── style.css        # Web UI styles
├── .env.example         # Template for API keys
└── .gitignore
```

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/Jauneetsingh/agentjob.git
cd agentjob
pip install -r requirements.txt
```

### 2. Set up your API key

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### 3. Add your resume

Place your PDF resume as `base_resume.pdf` in the project root.

### 4. Run the Web UI

```bash
python app.py
# Open http://localhost:5050
```

Or run the CLI pipeline:

```bash
python main.py              # Run once
python main.py --schedule   # Run daily at configured time
python main.py --email      # Send report via email (requires SMTP setup)
```

## Web UI Walkthrough

1. **Step 1 - Upload:** Upload your PDF resume. AI extracts your skills and suggests job roles.
2. **Step 2 - Configure:** Select/deselect skills and roles, choose locations, edit the AI prompt.
3. **Step 3 - Select Jobs:** Browse scraped LinkedIn results. Pick which jobs to apply for (no tokens spent yet).
4. **Step 4 - Results:** View match scores, tailoring notes, and download tailored PDFs.

## Configuration

Edit `config.yaml` to customize:

- **Search queries** -- fallback keywords if AI extraction fails
- **Locations** -- list of locations to search
- **Filters** -- experience level, job type, remote preference
- **AI model** -- GPT model and token limits
- **Schedule** -- daily run time for `--schedule` mode

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Scraping | `requests` + `BeautifulSoup` (LinkedIn guest API) |
| PDF parsing | `pdfplumber` |
| AI tailoring | OpenAI GPT-4o-mini |
| PDF generation | `fpdf2` |
| Web UI | Flask + vanilla JS + SSE |
| Config | YAML + dotenv |

## How Each Module Works

- **`scraper.py`** -- Uses LinkedIn's public guest job search API (no login needed). Fetches job listings and full descriptions with rate limiting.
- **`resume_parser.py`** -- Extracts text from your PDF resume using pdfplumber. Caches results to avoid re-parsing.
- **`resume_analyzer.py`** -- Sends your resume to GPT to generate targeted LinkedIn search queries (instead of hardcoded keywords).
- **`resume_tailor.py`** -- Takes your resume + a job description, asks GPT to rewrite the resume emphasizing relevant experience and keywords. Returns structured JSON.
- **`pdf_generator.py`** -- Converts the structured resume JSON into a clean PDF. Handles Unicode sanitization for font compatibility.
- **`email_sender.py`** -- Generates an HTML summary report. Can send via SMTP or save locally and open in browser.

## Requirements

- Python 3.10+
- OpenAI API key ([get one here](https://platform.openai.com/api-keys))
- A PDF resume

## License

MIT

"""Download the public reports used for testing into data/reports/.

The PDFs are not committed to this repo because their publishers own the
copyright. Run:  python scripts/download_reports.py
"""

import subprocess
import urllib.request
from pathlib import Path

REPORTS = {
    # UK government (Open Government Licence)
    "uk-dsit-ai-adoption-research-2026.pdf": "https://assets.publishing.service.gov.uk/media/6960f3924343a0da370869ba/AI_Adoption_Research_Report.pdf",
    # Consulting and business school reports
    "deloitte-state-of-ai-2026.pdf": "https://www.deloitte.com/content/dam/assets-shared/docs/about/2025/state-of-ai-2026-global.pdf",
    "wharton-gbk-ai-adoption-2025.pdf": "https://ai.wharton.upenn.edu/wp-content/uploads/2025/10/2025-Wharton-GBK-AI-Adoption-Report_Full-Report.pdf",
    "microsoft-new-future-of-work-2025.pdf": "https://www.microsoft.com/en-us/research/wp-content/uploads/2025/12/New-Future-Of-Work-Report-2025.pdf",
    "google-us-economic-impact-2025.pdf": "https://storage.googleapis.com/eir-national-report/2025.pdf",
}

folder = Path(__file__).resolve().parent.parent / "data" / "reports"
folder.mkdir(parents=True, exist_ok=True)
for name, url in REPORTS.items():
    target = folder / name
    if target.exists():
        print(f"already have {name}")
        continue
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            target.write_bytes(response.read())
        print(f"downloaded {name}")
    except Exception:
        # Some sites (e.g. microsoft.com) refuse Python's downloader but accept curl.
        result = subprocess.run(["curl", "-sSfL", "-o", str(target), url], capture_output=True)
        if result.returncode == 0:
            print(f"downloaded {name} (with curl)")
            continue
        target.unlink(missing_ok=True)
        print(f"FAILED {name}  (download it in a browser and save it as data/reports/{name})")

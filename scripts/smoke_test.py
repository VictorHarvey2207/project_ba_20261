"""Check a running deployment and write the result to reports/smoke_test.md.

    python scripts/smoke_test.py https://your-api.onrender.com --ui https://your-app.streamlit.app
"""
import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = {
    "neighborhood": "NAmes", "building_type": "1Fam", "living_area": 1500, "lot_area": 9500,
    "basement_area": 1000, "overall_quality": 6, "overall_condition": 5, "year_built": 1975,
    "bedrooms": 3, "full_bathrooms": 2, "half_bathrooms": 0, "garage_cars": 2,
    "reference_year": 2009, "reference_month": 6,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("api")
    parser.add_argument("--ui")
    args = parser.parse_args()
    api = args.api.rstrip("/")
    results = []

    def check(name, request, passed):
        started = time.monotonic()
        try:
            response = request()
            ok, note = passed(response), f"HTTP {response.status_code}"
        except (requests.RequestException, ValueError, KeyError) as error:
            ok, note = False, type(error).__name__
        results.append((name, "PASS" if ok else "FAIL", note, f"{time.monotonic() - started:.1f}s"))

    check("health (includes cold start)", lambda: requests.get(f"{api}/health", timeout=180),
          lambda r: r.json()["status"] == "ok")
    check("valid prediction", lambda: requests.post(f"{api}/predict", json=SAMPLE, timeout=60),
          lambda r: r.json()["lower_bound"] <= r.json()["estimated_price"] <= r.json()["upper_bound"])
    check("invalid input rejected",
          lambda: requests.post(f"{api}/predict", json={**SAMPLE, "living_area": -1}, timeout=60),
          lambda r: r.status_code == 422)
    if args.ui:
        check("UI reachable (form not exercised)", lambda: requests.get(args.ui, timeout=180),
              lambda r: r.ok)

    lines = ["# Smoke test", "", f"Run at {datetime.now(timezone.utc).isoformat()}", f"API: {api}",
             f"UI: {args.ui or 'not checked'}", "", "| Check | Result | Detail | Time |", "|---|---|---|---|",
             *[f"| {' | '.join(row)} |" for row in results], "",
             "Manual check still needed: submit the form in the UI from another device."]
    (ROOT / "reports/smoke_test.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    raise SystemExit(any(row[1] == "FAIL" for row in results))


if __name__ == "__main__":
    main()

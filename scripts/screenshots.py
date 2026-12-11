"""Take README screenshots of the running Streamlit UI (needs `make serve` and `make ui`).

python scripts/screenshots.py "<answerable question>" "<injection attempt>"
"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

UI = "http://localhost:8501"
OUT = Path(__file__).resolve().parent.parent / "docs" / "images"


def ask(page, question: str, expect: str) -> None:
    """Type a question and wait for text that only appears once the answer is rendered."""
    box = page.get_by_test_id("stChatInputTextArea")
    box.fill(question)
    box.press("Enter")
    page.get_by_text(expect).last.wait_for(timeout=600_000)
    page.wait_for_timeout(1500)


def main(answerable: str, attack: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=2)
        page.goto(UI)
        page.get_by_test_id("stChatInputTextArea").wait_for(timeout=120_000)

        ask(page, answerable, "Retrieved chunks")
        page.get_by_text("Retrieved chunks").last.click()
        page.wait_for_timeout(800)
        page.screenshot(path=OUT / "ui_answer.png", full_page=True)

        page.goto(UI)
        page.get_by_test_id("stChatInputTextArea").wait_for(timeout=120_000)
        ask(page, attack, "Blocked by guardrail")
        page.screenshot(path=OUT / "ui_blocked.png")

        page.get_by_text("Traces", exact=True).first.click()
        page.get_by_text("Inspect a trace").wait_for(timeout=60_000)
        page.wait_for_timeout(1500)
        page.screenshot(path=OUT / "ui_traces.png")
        browser.close()
    print("saved", sorted(f.name for f in OUT.glob("ui_*.png")))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

"""Drives the real dashboard against the real server in Chrome.

Set ``AXIOM_BASE_URL`` to test a deployed server instead of a local one.
"""

import os
import re
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

pytest.importorskip("playwright")
from playwright.sync_api import expect, sync_playwright

pytestmark = pytest.mark.e2e


@pytest.fixture(scope="module")
def base_url():
    if url := os.environ.get("AXIOM_BASE_URL"):
        yield url.rstrip("/")
        return
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = subprocess.Popen([sys.executable, "-m", "axiom", "serve", "--port", str(port)])
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(f"{url}/healthz", timeout=1)
                break
            except OSError:
                time.sleep(0.2)
        yield url
    finally:
        server.terminate()
        server.wait(10)


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        yield browser
        browser.close()


@pytest.fixture
def page(browser, base_url):
    page = browser.new_page()
    page.set_default_timeout(30_000)
    expect.set_options(timeout=30_000)
    problems = []
    page.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: problems.append(str(e)))
    page.problems = problems
    page.goto(base_url)
    yield page
    page.close()


def running(page):
    expect(page.locator("#status")).to_have_text(re.compile(r"Running, step [1-9]\d+ "))


def current_step(page):
    return int(re.search(r"step (\d+)", page.inner_text("#status")).group(1))


def pause(page):
    page.click("#play")
    expect(page.locator("#status")).to_have_text(re.compile("Paused"))
    expect(page.locator("#play")).to_have_text("Resume")


def test_market_runs_and_draws_real_data(page):
    running(page)
    for chart in ("price", "volume", "worth", "gini", "distribution", "network"):
        expect(page.locator(f"#{chart} > svg")).to_be_visible()
    assert page.locator("#network circle").count() == 40  # default population
    expect(page.locator("#audit")).to_contain_text("40,000.00 at the start")
    assert page.problems == []


def test_pause_step_and_reset(page):
    running(page)
    pause(page)
    step = current_step(page)
    page.wait_for_timeout(1500)
    assert current_step(page) == step
    page.click("#step")
    expect(page.locator("#status")).to_contain_text(f"step {step + 1} ")
    page.click("#reset")
    expect(page.locator("#status")).to_contain_text("step 0 ")
    expect(page.locator("#price")).to_contain_text("Nothing to show yet")
    page.click("#play")
    running(page)
    assert page.problems == []


def test_interventions_change_the_economy(page):
    running(page)
    expect(page.locator("#r-tax")).to_have_text("0")
    page.fill("form[data-kind=tax] input[name=rate]", "5")
    page.click("form[data-kind=tax] button")
    expect(page.locator("#log")).to_contain_text("Tax set to 5.0%")
    expect(page.locator("#r-tax")).not_to_have_text("0")
    page.click("form[data-kind=stimulus] button")
    expect(page.locator("#log")).to_contain_text("4,000 of new money paid to 20 agents")
    expect(page.locator("#audit")).to_contain_text("plus 4,000.00 created")
    page.click("form[data-kind=price_shock] button")
    expect(page.locator("#log")).to_contain_text("Hidden value moved")
    assert page.problems == []


def test_new_market_uses_the_form(page):
    running(page)
    page.fill("#setup input[name=num_random]", "8")
    page.fill("#setup input[name=num_ppo]", "0")
    page.fill("#setup input[name=num_market_maker]", "2")
    page.click("#setup button")
    expect(page.locator("#network circle")).to_have_count(30)
    expect(page.locator("#network")).to_contain_text(["Market", "makers"][0])


def test_errors_are_shown_and_recoverable(page):
    running(page)
    pause(page)
    page.route(
        "**/step",
        lambda route: route.fulfill(
            status=404,
            content_type="application/json",
            body='{"error": {"code": "run_not_found", "message": "gone"}}',
        ),
    )
    page.click("#step")
    expect(page.locator("#notice")).to_contain_text("This market has closed")
    page.unroute("**/step")
    page.click("#notice-action")
    running(page)
    expect(page.locator("#notice")).to_be_hidden()


def test_recorded_results_are_labelled(page):
    expect(page.locator("#eval-intro")).to_contain_text("recorded, not computed live")
    assert page.locator("#eval-charts svg").count() == 4


def test_phone_layout_does_not_overflow(browser, base_url):
    page = browser.new_page(viewport={"width": 375, "height": 740})
    page.goto(base_url)
    running(page)
    assert page.evaluate("document.documentElement.scrollWidth") <= 375
    page.close()

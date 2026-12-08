"""docs/index.html, the case-study page: figures, links, images and attribution.

Every figure on the page is wrapped in <span class="n">. Each one must appear,
word for word, in the README, so the page cannot drift from the results.
"""

import html
import re
from html.parser import HTMLParser

import pytest

from conftest import ROOT

PAGE = ROOT / "docs" / "index.html"
REPO = "https://github.com/feralvarez994/agro-decision-engine"


class Page(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.figures, self.links, self.images, self.text = [], [], [], []
        self._depth = 0          # nesting inside a span.n
        self._buf = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "span" and "n" in (a.get("class") or "").split():
            self._depth, self._buf = 1, []
        elif tag == "span" and self._depth:
            self._depth += 1
        if tag == "a" and "href" in a:
            self.links.append(a["href"])
        if tag == "img":
            self.images.append(a)

    def handle_endtag(self, tag):
        if tag == "span" and self._depth:
            self._depth -= 1
            if not self._depth:
                self.figures.append("".join(self._buf))

    def handle_data(self, data):
        self.text.append(data)
        if self._depth:
            self._buf.append(data)


def normal(text):
    """One space between words; typographic dashes and minus as '-'."""
    text = html.unescape(text).replace("−", "-").replace("–", "-")
    return " ".join(text.split())


@pytest.fixture(scope="module")
def page():
    p = Page()
    p.feed(PAGE.read_text(encoding="utf-8"))
    return p


def test_every_figure_on_the_page_is_in_the_readme(page):
    readme = normal((ROOT / "README.md").read_text(encoding="utf-8"))
    assert len(page.figures) >= 30, "figures should be marked with <span class=\"n\">"
    missing = [f for f in page.figures if normal(f) not in readme]
    assert not missing, f"on the page but not in the README: {missing}"


def test_headline_figures_are_marked(page):
    """The numbers a reader takes away must be checked, so they must be marked."""
    for figure in ("A$106", "A$2", "69%", "50%", "56.3", "A$79 to 133", "−A$22 to +A$23"):
        assert figure in page.figures, figure


def test_images_exist_and_have_alt_text(page):
    assert {i["src"] for i in page.images} == {"price_fan_chart.png", "margin_distribution.png"}
    for img in page.images:
        assert (PAGE.parent / img["src"]).exists(), img["src"]
        assert len(img.get("alt", "")) > 30, img["src"]


def test_links_point_to_files_in_the_repository(page):
    blob = f"{REPO}/blob/main/"
    targets = [link[len(blob):] for link in page.links if link.startswith(blob)]
    assert {"README.md", "docs/forecast_protocol.md", "forecasts/forecast_log.csv"} <= set(targets)
    for path in targets:
        assert (ROOT / path).exists(), path
    assert REPO in page.links


def test_attribution_to_mla_silo_and_rba(page):
    text = normal(" ".join(page.text))
    assert "Reproduced courtesy of Meat & Livestock Australia Limited - www.mla.com.au" in text
    assert "SILO" in text and "CC BY 4.0" in text
    assert "Reserve Bank of Australia" in text


def test_no_email_address():
    assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", PAGE.read_text(encoding="utf-8"))


def test_mobile_viewport():
    assert 'name="viewport" content="width=device-width, initial-scale=1"' in PAGE.read_text(encoding="utf-8")

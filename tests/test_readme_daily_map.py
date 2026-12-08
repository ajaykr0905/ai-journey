"""The README Daily map lists each later day that the repository records.

Each row gives a day N, the date 2026-09-04 plus N days, and a focus. After
Day 70, the map has a row for each day with a PROGRESS.md row or a README
section. A README section belongs to the first day that its first paragraph
names. If its first paragraph names no day, the section belongs to the
largest day N of the config/day-N- files that it names. The focus of each
later row joins the headings of the sections of that day in README order,
with ", and " between two headings. Thus the map adds no claim. The last row
is the last day that the intro names.

The class uses unittest, so the discovery of the CI job ``test`` runs it.
"""

import datetime
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START = datetime.date(2026, 9, 4)
# The map had no row after this day before the later rows were added.
LAST_EARLIER_DAY = 70


def text(name):
    return (ROOT / name).read_text(encoding="utf-8")


def sections(markdown):
    """Each level-2 section of a Markdown text, as (heading, body)."""

    for part in markdown.split("\n## ")[1:]:
        heading, _, body = part.partition("\n")
        yield heading, body


def map_rows():
    """Each row of the Daily map table, as (day, date, focus)."""

    (body,) = [
        body for heading, body in sections(text("README.md")) if heading == "Daily map"
    ]
    table = [line for line in body.splitlines() if line.startswith("|")]
    assert table[:2] == ["| Day | Date | Focus |", "|---:|:---:|---|"], table[:2]
    rows = []
    for line in table[2:]:
        day, date, focus = (cell.strip() for cell in line.strip("|").split("|", 2))
        rows.append((int(day), date, focus))
    return rows


def section_day(body):
    """The day of one README section, or None if the section names no day."""

    first_paragraph = body.strip().split("\n\n", 1)[0]
    named = re.search(r"\bDay (\d+)\b", first_paragraph)
    if named:
        return int(named[1])
    configs = re.findall(r"\bconfig/day-(\d+)-", body)
    return max((int(day) for day in configs), default=None)


def later_section_headings():
    """The headings of the README sections of each later day, in README order."""

    headings = {}
    for heading, body in sections(text("README.md")):
        day = section_day(body)
        if day is not None and day > LAST_EARLIER_DAY:
            headings.setdefault(day, []).append(heading)
    return headings


def joined_focus(headings):
    """The headings of one day as one focus, for example "Model A, and time B"."""

    first, *others = headings
    return ", and ".join([first] + [other[0].lower() + other[1:] for other in others])


def later_progress_days():
    """The days of the PROGRESS.md rows after the last earlier day."""

    days = re.findall(r"^\| (\d+) \|", text("PROGRESS.md"), flags=re.MULTILINE)
    return {int(day) for day in days if int(day) > LAST_EARLIER_DAY}


class DailyMapTests(unittest.TestCase):
    def test_each_row_follows_the_date_rule_in_day_order(self):
        rows = map_rows()
        days = [day for day, _, _ in rows]

        self.assertEqual(days, sorted(set(days)))
        self.assertEqual(rows[0][:2], (0, "2026-09-04"))
        for day, date, _ in rows:
            expected = START + datetime.timedelta(days=day)
            self.assertEqual(date, expected.isoformat(), day)

    def test_the_later_rows_are_the_days_of_progress_rows_and_sections(self):
        later = [day for day, _, _ in map_rows() if day > LAST_EARLIER_DAY]
        recorded = later_progress_days() | set(later_section_headings())

        self.assertTrue(later)
        self.assertEqual(later, sorted(recorded))

    def test_each_later_focus_joins_the_headings_of_the_sections_of_its_day(self):
        headings = later_section_headings()
        for day, _, focus in map_rows():
            if day > LAST_EARLIER_DAY:
                self.assertIn(day, headings)
                self.assertEqual(focus, joined_focus(headings[day]), day)

    def test_the_last_row_is_the_last_day_that_the_intro_names(self):
        intro = " ".join(text("README.md").split("\n## ", 1)[0].split())
        (last,) = re.findall(r"verified code through Day (\d+) of a 90-day", intro)

        self.assertEqual(map_rows()[-1][0], int(last))


if __name__ == "__main__":
    unittest.main()

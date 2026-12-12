"""Tests for the text window that goes into FinBERT (no torch needed).

These pin the decisions that cost or save hours of GPU time: which document is read, how
the SEC cover page is dropped, and how the window is trimmed.
"""

import unittest

from src.preprocess.features import tone

COVER = (
    "mmm-20240123 UNITED STATES SECURITIES AND EXCHANGE COMMISSION WASHINGTON, D.C. 20549 "
    "FORM 8-K CURRENT REPORT PURSUANT TO SECTION 13 OR 15(D) OF THE SECURITIES EXCHANGE ACT "
    "OF 1934 Date of report (Date of earliest event reported): March 8, 2024 3M COMPANY "
    "Check the appropriate box below if the Form 8-K filing is intended to simultaneously "
    "satisfy the filing obligation of the registrant under any of the following provisions: "
    "¨ Written communications pursuant to Rule 425 under the Securities Act "
)
ITEM_502 = (
    "Item 5.02 Departure of Directors or Certain Officers. "
    "On March 8, 2024, the Board appointed William Brown as Chief Executive Officer, "
    "effective May 1, 2024. Mr. Roman will become Executive Chairman. "
)
TAIL = (
    "Item 9.01 Financial Statements and Exhibits. (d) Exhibits. 99.1 Press release. "
    "SIGNATURES Pursuant to the requirements of the Securities Exchange Act of 1934, "
    "the registrant has duly caused this report to be signed on its behalf."
)
PRESS = (
    "Document Exhibit 99.1 3M Delivers Strong Fourth-Quarter Results; Improves Margins. "
    "ST. PAUL, Minn. – Jan. 23, 2024 − 3M today reported fourth-quarter results. "
    "Adjusted earnings per share were $2.42, up 11 percent year over year. "
    "The company raised its full-year outlook for free cash flow. "
)


def record(docs):
    return {
        "ticker": "MMM",
        "accession": "0000066740-24-000001",
        "accepted": "2024-03-12T10:32:01.000Z",
        "form": "8-K",
        "items": "5.02",
        "documents": docs,
    }


class CoverPageTests(unittest.TestCase):
    def test_strips_cover_and_tail(self):
        body = tone.strip_cover_page(COVER + ITEM_502 + TAIL)
        self.assertTrue(body.startswith("Item 5.02"))
        self.assertIn("William Brown", body)
        self.assertNotIn("SIGNATURES", body)
        self.assertNotIn("UNITED STATES SECURITIES", body)

    def test_returns_text_unchanged_when_no_item_marker(self):
        self.assertEqual(tone.strip_cover_page("plain text"), "plain text")

    def test_exhibit_header_stripped(self):
        self.assertTrue(tone.strip_exhibit_header(PRESS).startswith("3M Delivers"))
        self.assertTrue(
            tone.strip_exhibit_header("Exhibit 99.1 Something happened.").startswith("Something")
        )

    def test_repeated_exhibit_headers_stripped(self):
        # real filings ship "EX-99 Exhibit 99 FOR IMMEDIATE RELEASE Net sales of ..."
        text = "EX-99 Exhibit 99 FOR IMMEDIATE RELEASE Net sales of $5.1 billion were down."
        self.assertTrue(tone.strip_exhibit_header(text).startswith("FOR IMMEDIATE RELEASE"))


class BoilerplateTests(unittest.TestCase):
    def test_cuts_safe_harbour_tail(self):
        text = ("Apollo reported first quarter results. Net sales of $5.0 billion were down 3 "
                "percent on lower volume across every operating segment in the period. "
                "This press release contains forward-looking statements that anticipate "
                "results based on our estimates and are subject to uncertainty.")
        cut = tone.cut_boilerplate(text)
        self.assertIn("Net sales of $5.0 billion", cut)
        self.assertNotIn("forward-looking", cut)

    def test_boilerplate_only_stub_is_rejected(self):
        # nothing but the disclaimer: better no window than a window of lawyers
        self.assertEqual(tone.cut_boilerplate("Forward-looking statements."), "")

    def test_pure_boilerplate_exhibit_falls_back_to_body(self):
        # CF Industries ships slide backups whose exhibit is only a safe-harbour page.
        rec = record([
            {"type": "8-K", "text": COVER + ITEM_502 + TAIL},
            {"type": "EX-99.1", "text": "Document Exhibit 99.1 Safe harbor statement. All "
                                        "statements other than historical facts are forward "
                                        "- looking statements."},
        ])
        kind, text = tone.best_document(rec)
        self.assertEqual(kind, "body")
        self.assertIn("William Brown", text)


class SentenceTests(unittest.TestCase):
    def test_keeps_abbreviations_intact(self):
        sents = tone.sentences(
            "D.R. HORTON reports results. Sales in the U.S. rose 6 percent in Jan. 2024. Done."
        )
        self.assertIn("D.R. HORTON", sents[0])
        self.assertTrue(any("U.S. rose" in s for s in sents), sents)

    def test_splits_on_bullets(self):
        sents = tone.sentences("Results: • Sales up 3% • EPS down 2%")
        self.assertTrue(any(s.startswith("Sales up") for s in sents), sents)
        self.assertTrue(any(s.startswith("EPS down") for s in sents), sents)


class DocumentChoiceTests(unittest.TestCase):
    def test_prefers_exhibit_991(self):
        kind, text = tone.best_document(
            record([
                {"type": "8-K", "text": COVER + ITEM_502},
                {"type": "EX-99.2", "text": "Document Exhibit 99.2 second"},
                {"type": "EX-99.1", "text": PRESS},
            ])
        )
        self.assertEqual(kind, "exhibit")
        self.assertIn("Strong Fourth-Quarter", text)

    def test_falls_back_to_body_and_keeps_item_text(self):
        kind, text = tone.best_document(record([{"type": "8-K", "text": COVER + ITEM_502 + TAIL}]))
        self.assertEqual(kind, "body")
        self.assertIn("William Brown", text)

    def test_no_documents(self):
        kind, text = tone.best_document(record([]))
        self.assertEqual(kind, "none")
        self.assertEqual(text, "")


class SignalWindowTests(unittest.TestCase):
    def test_reports_kind_and_keeps_headline(self):
        text, kind = tone.signal_text(record([{"type": "EX-99.1", "text": PRESS}]))
        self.assertEqual(kind, "exhibit")
        self.assertIn("Strong Fourth-Quarter", text)

    def test_respects_max_chars(self):
        text, _ = tone.signal_text(record([{"type": "EX-99.1", "text": PRESS}]),
                                   max_chars=80)
        self.assertLessEqual(len(text), 80)

    def test_picks_keyword_sentences_beyond_the_lead(self):
        filler = "The company also noted various other matters of a routine nature."
        docs = [{"type": "EX-99.1", "text": f"{PRESS} {filler} {filler} "
                                           "Dividends were increased by 5 percent."}]
        text, _ = tone.signal_text(record(docs), lead_sentences=2, max_chars=1200)
        self.assertIn("Dividends were increased", text)

    def test_empty_filing_is_safe(self):
        text, kind = tone.signal_text(record([{"type": "8-K", "text": ""}]))
        self.assertEqual(text, "")
        self.assertEqual(kind, "body")


if __name__ == "__main__":
    unittest.main()

"""Event features.  Each module is a pure function of filings and/or prices -> long frame.

Planned, in the order they earn their place (see agent/STATE.md):

items     item-type composition, 8-K/A, exhibit structure            sparse, weak alone
numbers   EPS/revenue YoY, guidance language, dividends, buybacks     sparse, sharp
tone      FinBERT sentence scores + Loughran-McDonald lexicon         medium
reaction  event-day abnormal return / volume / gap                    dense, strongest
slow      decayed aggregate of the above over 40-90 days             DENSE, the pass mark

Rule for every module here (ADR-005): pure function, input frame -> output frame, no IO,
covered by a test, and the number it produced must be reproducible from its ``trials/``
record.
"""

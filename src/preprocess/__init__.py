"""Preprocessing: raw pack + prices -> model-ready panels.

Modules
-------
calendar   the 16:00 ET session mapping (pure, no IO) -- the timing contract
filings    read the 8-K pack into filing-level and document-level tables
prices     Yahoo adjusted closes -> price panel -> trading calendar
labels     close-to-close returns, sector-excessed
features/  event features (items, numbers, tone, reaction, slow state)
dataset    assemble X / y panels
"""

"""Shared Qt pieces for the control panel and the two quick-launch apps.

Everything visual lives here so the three windows look like one product:
`theme` holds the palette and stylesheet, `tasks` runs NPU work off the GUI
thread, `recorder` owns the microphone subprocess, and `widgets` holds the
small composites (cards, tiles, badges) the pages are built from.
"""

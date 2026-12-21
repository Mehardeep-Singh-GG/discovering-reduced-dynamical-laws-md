#!/usr/bin/env python3
"""
verify_reproducibility.py
=========================
Public entry point for verifying data integrity, unique sampling accounting,
reference formatting, and PDF build checks for the Journal of Molecular
Modeling revision (release `jmm-revision-v2.0`).

Usage:
    python3 verify_reproducibility.py
"""
from version7_revision.verify_all_provenance import main

if __name__ == "__main__":
    raise SystemExit(main())

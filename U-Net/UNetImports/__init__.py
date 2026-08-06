"""
UNetImports package.

Ensures sibling top-level packages (e.g. `GenerateData`) are importable when
scripts are executed from subdirectories (like U-Net/AnalyseTrainingResults),
by adding the project root to sys.path on import.
"""

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

__all__ = []

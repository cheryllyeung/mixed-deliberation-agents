"""pytest options. --rerun-analysis also runs the test that reruns the whole pre-registered analysis (about two
minutes; it needs the main run logs under runs/main, which are not tracked by git)."""
import pytest


def pytest_addoption(parser):
    parser.addoption("--rerun-analysis", action="store_true", default=False,
                     help="rerun scripts/run_analysis.py and compare every result file with the committed one")


def pytest_configure(config):
    config.addinivalue_line("markers", "rerun_analysis: reruns the whole pre-registered analysis (slow; needs runs/main)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--rerun-analysis"):
        return
    skip = pytest.mark.skip(reason="slow: run with --rerun-analysis")
    for item in items:
        if "rerun_analysis" in item.keywords:
            item.add_marker(skip)

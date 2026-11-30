"""One report file per test run; keeps the newest ones."""

from datetime import datetime

import pytest

KEEP = 50


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    if config.option.xmlpath:
        return
    folder = config.rootpath / ".test-logs"
    for old in sorted(folder.glob("*.xml"))[:-(KEEP - 1)]:
        old.unlink(missing_ok=True)
    config.option.xmlpath = str(folder / f"{datetime.now():%Y%m%d-%H%M%S-%f}.xml")

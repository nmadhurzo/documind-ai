"""Logging setup: one consistent format for every module.

Usage anywhere in the app:
    import logging
    logger = logging.getLogger(__name__)
    logger.info("Something happened")
"""

import logging
import sys

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=level,
        format=LOG_FORMAT,
        stream=sys.stdout,
        force=True,  # replace any handlers configured earlier
    )
    # Our own middleware logs each request with its duration (see main.py),
    # so silence Uvicorn's built-in access log to avoid duplicate lines.
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

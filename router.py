"""
router.py  –  Bridge between unified main.py lifespan and adt_KAG sub-app
=========================================================================
Provides ``set_pipeline()`` so that ``main.py`` can inject a pre-initialised
AdtKagPipeline instance into the adt_KAG sub-application without the
sub-app needing to create its own during its lifespan.
"""
from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger("adt_KAG")

# The pipeline reference shared with app.py
_pipeline_ref: Optional[object] = None


def set_pipeline(pipeline) -> None:
    """Called by main.py lifespan to inject the initialised pipeline."""
    global _pipeline_ref
    _pipeline_ref = pipeline
    # Also set it directly in the sub-app module so endpoints use it
    try:
        from examples.adt_KAG import app as app_module
        app_module.pipeline = pipeline
        logger.info("adt_KAG router: pipeline injected into sub-app")
    except Exception:
        # Fallback: try relative import (when adt_KAG dir is on sys.path)
        try:
            import app as app_module  # type: ignore[import]
            app_module.pipeline = pipeline
            logger.info("adt_KAG router: pipeline injected via direct import")
        except Exception as exc:
            logger.warning("adt_KAG router: could not inject pipeline — %s", exc)


def get_pipeline():
    """Return the currently configured pipeline (or None)."""
    return _pipeline_ref

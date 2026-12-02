"""Earth Engine authentication and initialization."""
from __future__ import annotations

import ee


def init_ee(cfg: dict) -> None:
    """Initialize Earth Engine for the configured cloud project.

    The first run on a machine triggers the browser sign-in; later runs reuse
    the stored credentials.
    """
    project = cfg["earth_engine"]["project"]
    try:
        ee.Initialize(project=project)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=project)
    print(f"Earth Engine initialized (project: {project})")

"""web/openapi.json (and the types generated from it) must match the API.

If this fails, run `cd web && npm run gen:api` and commit the result.
"""

import json
from pathlib import Path

from studio.api.main import create_app


def test_the_web_apps_openapi_snapshot_is_current(storage_root, clean_db):
    snapshot = json.loads((Path(__file__).parents[1] / "web" / "openapi.json").read_text())
    assert create_app(storage_root, clean_db).openapi() == snapshot

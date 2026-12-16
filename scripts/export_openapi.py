"""Write the API's OpenAPI schema to a file (default: web/openapi.json).

The web app generates its request types from it: `cd web && npm run gen:api`.
"""

import json
import sys
from pathlib import Path

from studio.api.main import create_app

out = Path(sys.argv[1] if len(sys.argv) > 1 else "web/openapi.json")
out.write_text(json.dumps(create_app().openapi(), indent=2, sort_keys=True) + "\n")
print(f"wrote {out}")

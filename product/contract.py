"""Generate the checked-in contract and validate it without a persistent database."""

import json
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory

from openapi_spec_validator import validate

from product.api import HERE, create_app


def schema():
    with TemporaryDirectory() as temp:
        spec = create_app(
            Path(temp) / "schema.sqlite3", secrets.token_urlsafe(32)
        ).openapi()
        validate(spec)
        return spec


if __name__ == "__main__":
    (HERE / "openapi.json").write_text(
        json.dumps(schema(), ensure_ascii=False, indent=2) + "\n"
    )
    print("Validated OpenAPI 3.1")

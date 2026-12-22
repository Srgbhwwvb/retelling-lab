import os
import secrets

import uvicorn

from product.api import ROOT, create_app


def main():
    os.umask(0o077)
    token = secrets.token_urlsafe(32)
    app = create_app(ROOT / "private" / "workstation" / "cases.sqlite3", token)
    print("Откройте http://127.0.0.1:8765 и введите ключ этого запуска.", flush=True)
    print(token, flush=True)
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8765,
        workers=1,
        access_log=False,
        proxy_headers=False,
        log_level="warning",
    )


if __name__ == "__main__":
    main()

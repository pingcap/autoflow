"""Prepare first-start configuration for a disposable E2E TiDB cluster."""

import hashlib
import json
import os
import sys
from pathlib import Path


def main() -> None:
    directory = Path(sys.argv[1]).resolve(strict=True)
    os.umask(0o077)
    password = os.environ["E2E_TIDB_PASSWORD"]
    if not password:
        raise ValueError("E2E_TIDB_PASSWORD must be set")

    # TiDB's mysql_native_password verifier keeps the password out of the SQL file.
    first_hash = hashlib.sha1(password.encode()).digest()
    verifier = "*" + hashlib.sha1(first_hash).hexdigest().upper()
    init_sql = directory / "initialize.sql"
    with init_sql.open("x") as stream:
        stream.write(
            f"CREATE USER 'autoflow_e2e'@'%' IDENTIFIED WITH mysql_native_password AS '{verifier}';\n"
            "GRANT ALL PRIVILEGES ON `test`.* TO 'autoflow_e2e'@'%';\n"
        )
    with (directory / "tidb.toml").open("x") as stream:
        stream.write(
            f"initialize-sql-file = {json.dumps(str(init_sql), ensure_ascii=False)}\n"
            "[security]\n"
            "secure-bootstrap = true\n"
        )


if __name__ == "__main__":
    main()

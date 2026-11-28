"""Fictional sort-code and account-number formatting.

The mapping is a hash of the payee id. It is stable and unique enough for a
demo. These are not real bank identifiers and must not be treated as such.
"""

from __future__ import annotations

import hashlib
import re

SORT_CODE_RE = re.compile(r"^\d{2}-\d{2}-\d{2}$")
ACCOUNT_RE = re.compile(r"^\d{8}$")


def sort_code_and_account(payee_id: str) -> tuple[str, str]:
    digest = hashlib.sha256(payee_id.encode("utf-8")).hexdigest()
    first = int(digest[0:2], 16) % 100
    second = int(digest[2:4], 16) % 100
    third = int(digest[4:6], 16) % 100
    account = int(digest[6:14], 16) % 100_000_000
    return f"{first:02d}-{second:02d}-{third:02d}", f"{account:08d}"

#!/usr/bin/env python3
"""Look for identifying details in files before they go to the council.

Usage: python3 -I check_private.py FILE [FILE ...]

Flags emails, links, phone numbers, @handles, issue or PR numbers, dollar amounts,
and every term in ~/.config/council/private-terms.txt (one per line, # for comments).
Exits 1 if it finds anything. A clean result is not proof: read the text too.
"""
import re
import sys
from pathlib import Path

TERMS = Path.home() / ".config" / "council" / "private-terms.txt"
PATTERNS = {
    "email": r"[\w.+-]+@[\w-]+\.\w+",
    "link": r"https?://\S+|\b(?:www\.|github\.com|linkedin\.com)\S*",
    "phone": r"(?<!\d)(?:\+?\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d)",
    "handle": r"(?<![\w.])@[A-Za-z][\w-]+",
    "issue or PR number": r"(?<!\w)#\d+",
    "dollar amount": r"\$\d[\d,.]*",
}


def main() -> int:
    files = sys.argv[1:]
    if not files:
        print(__doc__)
        return 2
    checks = [(kind, re.compile(rx)) for kind, rx in PATTERNS.items()]
    if TERMS.exists():
        for line in TERMS.read_text(encoding="utf-8").splitlines():
            term = line.strip()
            if term and not term.startswith("#"):
                checks.append(("private term", re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.I)))
    else:
        print(f"warning: {TERMS} is missing, so no names were checked")
    found = 0
    for name in files:
        for n, line in enumerate(Path(name).read_text(encoding="utf-8").splitlines(), 1):
            for kind, rx in checks:
                for m in rx.finditer(line):
                    found += 1
                    print(f"{name}:{n}: {kind}: {m.group(0)}")
    print(f"{found} possible identifying detail(s) in {len(files)} file(s)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())

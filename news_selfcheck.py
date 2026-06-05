"""Self-check for daily news reports — enforce arXiv papers only in academic section.

Usage:
    python -m duonews.news_selfcheck --date 2026-06-04     # check specific date
    python -m duonews.news_selfcheck --all                  # check all reports
    python -m duonews.news_selfcheck --last 5               # check last N reports
"""

from __future__ import annotations

import argparse, glob, os, re, sys

NEWS_DIR = r"C:\Users\Chucky\Documents\Obsidian Vault\claude专属文件夹\news"

ARXIV_ID = re.compile(r"\(?(26\d{2}\.\d{4,5})\b\)?")
ACADEMIC_SECTION = re.compile(r"(?:ar[xX]iv|学术|论文|论文筛选)", re.IGNORECASE)
NON_ACADEMIC_SECTIONS = re.compile(
    r"^(?:#{1,3}\s*)?(?:AI/科技|AI营销|中美/AI治理|地缘/宏观|政策/法律|民生观察|就业|教育|消费|基层治理|GitHub)",
    re.IGNORECASE,
)


def check_report(filepath: str) -> list[dict]:
    """Scan a single report. Returns list of violation dicts."""
    violations = []
    in_academic = False
    current_section = ""

    with open(filepath, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            # Track what section we're in
            if NON_ACADEMIC_SECTIONS.match(line.strip()):
                current_section = line.strip().lstrip("#").strip()
                in_academic = False
            elif ACADEMIC_SECTION.search(line.strip()):
                in_academic = True
                continue

            if in_academic:
                continue

            m = ARXIV_ID.search(line)
            if m:
                violations.append({
                    "line": lineno,
                    "section": current_section or "unknown",
                    "arxiv_id": m.group(1),
                    "snippet": line.strip()[:100],
                })

    return violations


def main():
    parser = argparse.ArgumentParser(description="Check news reports for arXiv placement rules")
    parser.add_argument("--date", help="Specific date YYYY-MM-DD")
    parser.add_argument("--all", action="store_true", help="Check all reports")
    parser.add_argument("--last", type=int, default=10, help="Check last N reports")
    args = parser.parse_args()

    if args.date:
        fp = os.path.join(NEWS_DIR, f"{args.date}.md")
        if not os.path.exists(fp):
            print(f"[selfcheck] No report for {args.date}", file=sys.stderr)
            sys.exit(1)
        files = [fp]
    elif args.all:
        files = sorted(glob.glob(os.path.join(NEWS_DIR, "20*.md")))
    else:
        files = sorted(glob.glob(os.path.join(NEWS_DIR, "20*.md")))[-args.last:]

    total_violations = 0
    for fp in files:
        fname = os.path.basename(fp)
        violations = check_report(fp)
        total_violations += len(violations)
        status = "❌ FIX" if violations else "✅ OK"
        print(f"{status}  {fname}  ({len(violations)} violations)", file=sys.stderr)
        for v in violations:
            print(f"  L{v['line']:>4} [{v['section']:<30}] {v['arxiv_id']}  {v['snippet']}", file=sys.stderr)

    print(f"\nTotal: {len(files)} reports, {total_violations} violations", file=sys.stderr)
    sys.exit(1 if total_violations > 0 else 0)


if __name__ == "__main__":
    main()

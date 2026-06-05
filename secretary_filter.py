"""Secretary-problem two-phase filter for news search results.

Phase 1 (calibration): Look at ~37% (1/e) of results to establish quality baseline.
Phase 2 (selection): Pick items exceeding baseline from remaining results.

Usage:
    python duonews/secretary_filter.py --date 2026-06-01 [--target 25]
    python duonews/secretary_filter.py --from-json candidates.json --target 25

Output: JSON with filtered result set + comparison stats vs naive top-N.
"""

from __future__ import annotations

import argparse, json, math, random, sys
from datetime import date
from pathlib import Path

HARNESS_DIR = Path(__file__).resolve().parent
CACHE_PATH = HARNESS_DIR / ".constraint_cache.json"

# ── reuse snippet_scorer scoring, but self-contained for standalone use ──────

from collections import Counter
from difflib import SequenceMatcher

DOMAIN_WEIGHTS: dict[str, dict] = {
    "AI营销": {
        "weight": 3,
        "keywords": ["营销","广告","品牌","内容创作","文案","电商","投放",
                     "流量","增长","social media","KOL","内容生成","创意",
                     "智算","办公","协作","企业服务","SaaS","B2B"],
    },
    "Agent/工具": {
        "weight": 3,
        "keywords": ["Agent","智能体","agentic","多Agent","coordination",
                     "工具使用","自动化","workflow","orchestrat","multi-agent",
                     "LLM agent","coding agent"],
    },
    "社会心理": {
        "weight": 2,
        "keywords": ["社会","心理","认知","行为","social","cognitive",
                     "偏见","信任","cooperation","collective","decision",
                     "human decision","persuasi"],
    },
    "脑机接口": {
        "weight": 2,
        "keywords": ["脑机","BCI","neural signal","EEG","脑电","神经信号","brain-computer"],
    },
    "具身智能": {
        "weight": 2,
        "keywords": ["具身","机器人","embodied","robotics","world model",
                     "世界模型","sensorimotor"],
    },
    "未来预测": {
        "weight": 1,
        "keywords": ["预测","趋势","未来","forecast","前瞻","scenario",
                     "路径","2027","2030","路线图"],
    },
}


def _domain_score(headline: str, summary: str) -> tuple[float, list[str]]:
    text = f"{headline} {summary}".lower()
    total = 0.0
    matched = []
    for domain, cfg in DOMAIN_WEIGHTS.items():
        hits = 0
        for kw in cfg["keywords"]:
            if kw.lower() in text:
                hits += 1
        if hits > 0:
            capped = min(hits, 4)
            total += cfg["weight"] * capped * 0.5
            matched.append(domain)
    return round(total, 1), matched


def _cross_source_score(item: dict, all_items: list[dict]) -> float:
    title = item.get("headline", "")
    if not title:
        return 0.0
    similar = 0
    for other in all_items:
        if other is item:
            continue
        other_title = other.get("headline", "")
        if not other_title:
            continue
        ratio = SequenceMatcher(None, title[:80], other_title[:80]).ratio()
        if ratio > 0.45:
            # Check distinct source URLs
            s_urls = _extract_urls(item)
            o_urls = _extract_urls(other)
            if s_urls and o_urls and s_urls[0] != o_urls[0]:
                similar += 1
    return min(similar, 3) * 1.5


def _extract_urls(item: dict) -> list[str]:
    sources = item.get("sources", [])
    if not sources or not isinstance(sources, list):
        return []
    urls = []
    for s in sources:
        if isinstance(s, dict):
            u = s.get("url", "")
        else:
            u = str(s)
        if u:
            urls.append(u)
    return urls


def _section_bonus_matrix(items: list[dict]) -> dict:
    counter = Counter(i.get("section", "") for i in items if i.get("section"))
    return {i.get("id", ""): (1.0 if counter.get(i.get("section", ""), 0) <= 3 else 0)
            for i in items}


def score_one(item: dict, all_items: list[dict], section_bonuses: dict) -> float:
    """Compute composite score for one snippet."""
    h = item.get("headline", "")
    s = item.get("summary", "")
    d_score, _ = _domain_score(h, s)
    cs_score = _cross_source_score(item, all_items)
    sec_bonus = section_bonuses.get(item.get("id", ""), 0)
    return d_score + cs_score + sec_bonus


# ── Two-phase filtering ──────────────────────────────────────────────────────


def secretary_filter(
    items: list[dict],
    target: int = 25,
    calibration_ratio: float = 0.37,
    seed: int = 42,
) -> dict:
    """Apply two-phase secretary filter to scored items.

    Returns dict with 'selected', 'baseline_score', 'stats', 'comparison'.
    """
    if len(items) <= target:
        # Not enough items to filter — return all
        items_sorted = sorted(items, key=lambda x: x["total_score"], reverse=True)
        return {
            "selected": items_sorted,
            "baseline_score": 0,
            "phase1_count": 0,
            "phase2_count": len(items),
            "skipped_below_baseline": 0,
            "note": "total ≤ target, no filtering applied",
        }

    # Stable shuffle for reproducibility
    rng = random.Random(seed)
    indices = list(range(len(items)))
    rng.shuffle(indices)

    split = max(1, math.floor(len(items) * calibration_ratio))
    cal_indices = indices[:split]
    sel_indices = indices[split:]

    # Phase 1: calibration — score calibration set, compute baseline
    section_bonuses = _section_bonus_matrix(items)
    cal_scored = []
    for i in cal_indices:
        item = items[i]
        score = score_one(item, items, section_bonuses)
        cal_scored.append((i, score))

    if not cal_scored:
        return {"selected": items[:target], "baseline_score": 0,
                "phase1_count": 0, "phase2_count": len(items),
                "skipped_below_baseline": 0}

    # Baseline = mean of top 30% scores in calibration (slightly more selective than mean)
    cal_scores = sorted([s for _, s in cal_scored], reverse=True)
    top_cut = max(1, len(cal_scores) // 3)
    baseline = sum(cal_scores[:top_cut]) / top_cut

    # Phase 2: selection — pick items exceeding baseline from remaining
    selected = []
    skipped = 0
    for i in sel_indices:
        item = items[i]
        score = score_one(item, items, section_bonuses)
        if score >= baseline:
            selected.append({**item, "total_score": round(score, 1)})
            if len(selected) >= target:
                break
        else:
            skipped += 1

    # If not enough above baseline, top-up from remaining sorted by score
    if len(selected) < target:
        remaining = []
        for i in sel_indices:
            item = items[i]
            score = score_one(item, items, section_bonuses)
            remaining.append({**item, "total_score": round(score, 1)})
        remaining.sort(key=lambda x: x["total_score"], reverse=True)
        for r in remaining:
            if r not in selected:
                selected.append(r)
                if len(selected) >= target:
                    break

    # Compute comparison: naive top-N vs secretary-filtered
    all_scored = []
    for item in items:
        score = score_one(item, items, section_bonuses)
        all_scored.append({**item, "total_score": round(score, 1)})
    all_scored.sort(key=lambda x: x["total_score"], reverse=True)
    naive_top = all_scored[:target]

    # Overlap between methods
    naive_ids = {n.get("id", n.get("headline", "")) for n in naive_top}
    sec_ids = {s.get("id", s.get("headline", "")) for s in selected}
    overlap = naive_ids & sec_ids
    only_naive = naive_ids - sec_ids
    only_sec = sec_ids - naive_ids

    return {
        "selected": selected,
        "baseline_score": round(baseline, 1),
        "phase1_count": len(cal_indices),
        "phase2_count": len(sel_indices),
        "skipped_below_baseline": skipped,
        "comparison": {
            "naive_top_n_count": len(naive_top),
            "secretary_count": len(selected),
            "overlap": len(overlap),
            "only_in_naive": len(only_naive),
            "only_in_secretary": len(only_sec),
            "avg_score_naive": round(sum(n["total_score"] for n in naive_top) / len(naive_top), 1) if naive_top else 0,
            "avg_score_secretary": round(sum(s["total_score"] for s in selected) / len(selected), 1) if selected else 0,
            "only_naive_samples": [s for s in naive_top[:5] if s.get("id", s.get("headline", "")) in only_naive],
            "only_sec_samples": [s for s in selected[:5] if s.get("id", s.get("headline", "")) in only_sec],
        },
    }


# ── Input loading ────────────────────────────────────────────────────────────

def load_from_db(date_str: str) -> list[dict]:
    """Load snippets from DuoNewsDB for a given date."""
    from duonews.indexer import DuoNewsDB
    db = DuoNewsDB()
    snippets = db.get_news_snippets(date=date_str)
    db.close()
    return snippets


def load_from_json(path: str) -> list[dict]:
    """Load candidate items from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        # Try common keys
        for key in ("snippets", "news", "items", "results"):
            if key in data:
                return data[key]
        return [data]
    return []


def _ensure_headline(item: dict) -> dict:
    """Normalize item to have headline and summary."""
    if "headline" not in item:
        item["headline"] = item.get("title", item.get("id", "untitled"))
    if "summary" not in item:
        item["summary"] = item.get("text", item.get("description", ""))[:200]
    return item


# ── Stratified (per-section) two-phase filtering ──────────────────────────────

# Section → target proportion mapping (matches news-template v3.3)
SECTION_QUOTAS: dict[str, float] = {
    "AI/Tech":              0.30,   # 30% — largest section
    "AI Marketing":          0.10,   # 10% — core focus but smaller pool
    "US-China-AI-Governance":0.12,   # 12%
    "Geopolitics-Macro":     0.12,   # 12%
    "Policy/Law":            0.10,   # 10%
    "arXiv":                 0.10,   # 10%
    "livelihood":            0.08,   # 8%
    "academic-search":       0.04,   # 4% — spillover from arXiv
    "academic-high-impact":  0.04,   # 4%
}

# Normalize section aliases to canonical names
SECTION_ALIASES = {
    "Ai/Tech": "AI/Tech", "AI/Tech": "AI/Tech", "ai/tech": "AI/Tech",
    "AI Marketing": "AI Marketing", "ai-marketing": "AI Marketing", "AI营销": "AI Marketing",
    "US-China-AI-Governance": "US-China-AI-Governance", "US-China": "US-China-AI-Governance",
    "Geopolitics-Macro": "Geopolitics-Macro", "Geopolitics": "Geopolitics-Macro",
    "Policy/Law": "Policy/Law", "policy-industry": "Policy/Law", "Policy": "Policy/Law",
    "arXiv": "arXiv", "arxiv": "arXiv",
    "livelihood": "livelihood", "Livelihood": "livelihood",
    "academic-search": "academic-search", "academic-high-impact": "academic-high-impact",
    "github-trending": "github-trending",
}


def _canonical_section(section: str) -> str:
    """Normalize section name to canonical."""
    return SECTION_ALIASES.get(section, section)


def stratified_secretary_filter(
    items: list[dict],
    target: int = 25,
    calibration_ratio: float = 0.37,
    quotas: dict | None = None,
    seed: int = 42,
) -> dict:
    """Apply secretary filter independently within each section, then combine.

    Guarantees cross-section diversity while still using two-phase selection per section.
    """
    if quotas is None:
        quotas = SECTION_QUOTAS

    rng = random.Random(seed)

    # Group by canonical section
    sections: dict[str, list[dict]] = {}
    for item in items:
        sec = _canonical_section(item.get("section", "other"))
        if sec not in sections:
            sections[sec] = []
        sections[sec].append(item)

    # Compute per-section targets proportional to quota, but only for sections with data
    active_sections = {s: len(v) for s, v in sections.items() if len(v) > 0}
    total_weight = sum(quotas.get(s, 0.02) for s in active_sections)
    if total_weight == 0:
        return {"selected": items[:target], "by_section": {}, "total_skipped": 0}

    section_results: dict[str, dict] = {}
    all_selected = []

    for sec, items_in_sec in active_sections.items():
        quota = quotas.get(sec, 0.02)
        sec_target = max(1, round(target * quota / total_weight))
        # Don't ask for more than available
        sec_target = min(sec_target, items_in_sec)

        if len(sections[sec]) <= sec_target:
            scored = []
            section_bonuses = _section_bonus_matrix(sections[sec])
            for it in sections[sec]:
                score = score_one(it, sections[sec], section_bonuses)
                scored.append({**it, "total_score": round(score, 1)})
            scored.sort(key=lambda x: x["total_score"], reverse=True)
            section_results[sec] = {
                "selected": scored, "items_in_section": len(sections[sec]),
                "sec_target": sec_target, "baseline": 0, "skipped": 0,
                "note": f"≤ target ({len(sections[sec])} ≤ {sec_target}), all included",
            }
            all_selected.extend(scored)
        else:
            # Run secretary filter within this section
            sub_result = secretary_filter(
                sections[sec], target=sec_target,
                calibration_ratio=calibration_ratio, seed=rng.randint(0, 10000),
            )
            section_results[sec] = {
                "selected": sub_result["selected"],
                "items_in_section": len(sections[sec]),
                "sec_target": sec_target,
                "baseline": sub_result["baseline_score"],
                "skipped": sub_result.get("skipped_below_baseline", 0),
                "note": "",
            }
            all_selected.extend(sub_result["selected"])

    # Global comparison: naive top-N across ALL sections
    all_scored = []
    section_bonuses = _section_bonus_matrix(items)
    for it in items:
        score = score_one(it, items, section_bonuses)
        all_scored.append({**it, "total_score": round(score, 1)})
    all_scored.sort(key=lambda x: x["total_score"], reverse=True)
    naive_top = all_scored[:target]

    naive_ids = {n.get("id", n.get("headline", "")) for n in naive_top}
    strat_ids = {s.get("id", s.get("headline", "")) for s in all_selected}

    return {
        "selected": all_selected,
        "by_section": {
            sec: {
                "quota_pct": f"{active_sections.get(sec,0)} items → {res['sec_target']} selected",
                "baseline": res["baseline"],
                "skipped": res["skipped"],
                "note": res.get("note", ""),
            }
            for sec, res in section_results.items()
        },
        "total_skipped": sum(r["skipped"] for r in section_results.values()),
        "comparison": {
            "naive_top_n_count": len(naive_top),
            "stratified_count": len(all_selected),
            "overlap": len(naive_ids & strat_ids),
            "only_in_naive": len(naive_ids - strat_ids),
            "only_in_stratified": len(strat_ids - naive_ids),
            "avg_score_naive": round(sum(n["total_score"] for n in naive_top) / len(naive_top), 1) if naive_top else 0,
            "avg_score_stratified": round(sum(s["total_score"] for s in all_selected) / len(all_selected), 1) if all_selected else 0,
            "section_counts_naive": dict(Counter(_canonical_section(n.get("section","")) for n in naive_top)),
            "section_counts_stratified": dict(Counter(_canonical_section(s.get("section","")) for s in all_selected)),
        },
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Secretary-problem two-phase news filter")
    parser.add_argument("--date", help="Date YYYY-MM-DD (loads from DuoNewsDB)")
    parser.add_argument("--from-json", help="JSON file path with candidate items")
    parser.add_argument("--target", type=int, default=25, help="Target output count (default: 25)")
    parser.add_argument("--ratio", type=float, default=0.37, help="Calibration ratio (default: 0.37)")
    parser.add_argument("--stratified", action="store_true", help="Use per-section stratified secretary filter")
    parser.add_argument("--no-comparison", action="store_true", help="Skip naive-vs-secretary comparison")
    args = parser.parse_args()

    if args.date:
        print(f"[secretary_filter] Loading snippets from DB for {args.date}...", file=sys.stderr)
        raw_items = load_from_db(args.date)
    elif args.from_json:
        print(f"[secretary_filter] Loading from {args.from_json}...", file=sys.stderr)
        raw_items = load_from_json(args.from_json)
    else:
        print("Error: provide --date or --from-json", file=sys.stderr)
        sys.exit(1)

    if not raw_items:
        print(json.dumps({"error": "no items loaded", "date": args.date}, ensure_ascii=False))
        return

    items = [_ensure_headline(it) for it in raw_items]
    mode = "stratified" if args.stratified else "flat"
    print(f"[secretary_filter] Loaded {len(items)} items, target={args.target}, ratio={args.ratio:.0%}, mode={mode}",
          file=sys.stderr)

    if args.stratified:
        result = stratified_secretary_filter(items, target=args.target, calibration_ratio=args.ratio)
    else:
        result = secretary_filter(items, target=args.target, calibration_ratio=args.ratio)

    # Print section-by-section stats for stratified
    if args.stratified:
        by_sec = result.get("by_section", {})
        if by_sec:
            print(f"\n{'='*60}", file=sys.stderr)
            print(f"  Per-section breakdown:", file=sys.stderr)
            for sec, info in sorted(by_sec.items()):
                print(f"  {sec:<30} baseline={info['baseline']:>5.1f}  skipped={info['skipped']:>3}  {info['quota_pct']}  {info.get('note','')}", file=sys.stderr)
            print(f"  Total skipped: {result['total_skipped']}", file=sys.stderr)
            print(f"{'='*60}", file=sys.stderr)

    # Print comparison stats
    comp = result.get("comparison", {})
    if comp and not args.no_comparison:
        method_label = "Stratified" if args.stratified else "Secretary"
        avg_label = "avg_score_stratified" if args.stratified else "avg_score_secretary"
        count_label = "stratified_count" if args.stratified else "secretary_count"
        only_label = "only_in_stratified" if args.stratified else "only_in_secretary"

        print(f"\n{'='*60}", file=sys.stderr)
        if not args.stratified:
            print(f"  Baseline score:       {result['baseline_score']:>6.1f}", file=sys.stderr)
            print(f"  Phase 1 (calibrate):  {result['phase1_count']:>6} items", file=sys.stderr)
            print(f"  Phase 2 (select):     {result['phase2_count']:>6} items", file=sys.stderr)
            print(f"  Skipped < baseline:   {result['skipped_below_baseline']:>6} items", file=sys.stderr)
            print(f"", file=sys.stderr)
        print(f"  Naive top-N avg score:    {comp['avg_score_naive']:>6.1f}", file=sys.stderr)
        print(f"  {method_label} avg score:  {comp[avg_label]:>6.1f}", file=sys.stderr)
        print(f"  Overlap:                  {comp['overlap']:>6} / {comp['naive_top_n_count']}", file=sys.stderr)
        print(f"  Only in naive:            {comp['only_in_naive']:>6}", file=sys.stderr)
        print(f"  Only in {method_label.lower()}:    {comp[only_label]:>6}", file=sys.stderr)
        if args.stratified:
            print(f"", file=sys.stderr)
            print(f"  Section spread naive:      {comp.get('section_counts_naive',{})}", file=sys.stderr)
            print(f"  Section spread stratified:  {comp.get('section_counts_stratified',{})}", file=sys.stderr)
        print(f"{'='*60}\n", file=sys.stderr)

    print(json.dumps(result["selected"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Preprocess daily news — condense 50+ raw snippets into a structured brief.

Reads ranked snippets from state.db (via snippet_scorer), groups by template
category, extracts entities and cross-source signals, and outputs a compact
structured markdown brief. Claude reads this brief instead of raw snippets.

Usage:
    python -m duonews --step preprocess --date 2026-05-25
"""

from __future__ import annotations

import sys
from collections import Counter
from datetime import date

from . import DAILY_BRIEF

# —— Category classification keywords ——————————————————————————————————————

_MARKETING_KW = [
    "营销", "广告", "品牌", "文案", "电商", "投放", "流量", "增长",
    "social media", "KOL", "内容生成", "创意", "智算", "办公", "协作",
    "企业服务", "SaaS", "B2B", "内容创作",
]

_TECH_KW = [
    "LLM", "GPT", "大模型", "模型", "Agent", "智能体", "芯片", "NVIDIA",
    "GPU", "机器人", "具身", "自动驾驶", "开源", "训练", "推理",
    "embedding", "transformer", "RLHF", "fine-tun",
]

_GOVERNANCE_KW = [
    "制裁", "出口管制", "chip ban", "贸易战", "关税", "AI治理",
    "AI安全", "对齐", "alignment", "监管", "白宫", "国会", "EU AI",
]

_GEO_KW = [
    "地缘", "军事", "冲突", "供应链", "能源", "通胀", "央行", "GDP",
    "geopolit", "war", "conflict", "NATO", "南海", "台海",
]

_POLICY_KW = [
    "政策", "法律", "法规", "合规", "数据法", "隐私", "知识产权",
    "版权", "专利", "GDPR", "数字法", "网络安全", "个人信息",
]

_LIVELIHOOD_KW = [
    "就业", "教育", "消费", "物价", "收入", "基层", "社区",
    "乡村", "县域", "招聘", "灵活用工", "学区", "零售", "养老",
]

def _get_date(date_str=None):
    return date_str or date.today().isoformat()


def _classify(headline, section, entities, summary):
    text = f"{headline} {summary} {' '.join(entities)}".lower()
    if section == "academic-high-impact":
        return "arXiv+学术"
    if section == "academic-search":
        return "AI/科技"
    if section == "livelihood":
        return "民生观察"
    for kw in _MARKETING_KW:
        if kw.lower() in text:
            return "AI营销"
    for kw in _GOVERNANCE_KW:
        if kw.lower() in text:
            return "中美/AI治理"
    for kw in _GEO_KW:
        if kw.lower() in text:
            return "地缘/宏观"
    for kw in _POLICY_KW:
        if kw.lower() in text:
            return "政策/法律"
    for kw in _LIVELIHOOD_KW:
        if kw.lower() in text:
            return "民生观察"
    for kw in _TECH_KW:
        if kw.lower() in text:
            return "AI/科技"
    return "AI/科技"


def _secondary_classify(headline, section, entities, summary, primary):
    text = f"{headline} {summary} {' '.join(entities)}".lower()
    checks = [
        ("AI营销", _MARKETING_KW),
        ("中美/AI治理", _GOVERNANCE_KW),
        ("地缘/宏观", _GEO_KW),
        ("政策/法律", _POLICY_KW),
        ("民生观察", _LIVELIHOOD_KW),
        ("AI/科技", _TECH_KW),
    ]
    best = None
    best_hits = 0
    for cat, kws in checks:
        if cat == primary:
            continue
        hits = sum(1 for kw in kws if kw.lower() in text)
        if hits > best_hits and hits >= 2:
            best_hits = hits
            best = cat
    return best


def _find_contradictions(ranked):
    positive_kw = ["缓和", "合作", "稳定", "突破", "增长", "开放", "和平", "协议",
                   "缓和", "de-escalat", "cooperation", "peace", "deal", "agreement",
                   "progress", "breakthrough"]
    negative_kw = ["冲突", "危机", "抵制", "制裁", "衰退", "对抗", "不持久", "风险",
                   "威胁", "失败", "conflict", "crisis", "sanction", "tension",
                   "war", "threat", "collapse", "resist"]

    pairs = []
    for i, a in enumerate(ranked):
        for b in ranked[i+1:]:
            a_ents = set(a.get("entities", []))
            b_ents = set(b.get("entities", []))
            if not (a_ents & b_ents):
                continue
            a_text = f"{a.get('headline','')} {a.get('summary','')}".lower()
            b_text = f"{b.get('headline','')} {b.get('summary','')}".lower()
            a_pos = any(kw.lower() in a_text for kw in positive_kw)
            a_neg = any(kw.lower() in a_text for kw in negative_kw)
            b_pos = any(kw.lower() in b_text for kw in positive_kw)
            b_neg = any(kw.lower() in b_text for kw in negative_kw)
            if (a_pos and not a_neg and b_neg and not b_pos) or \
               (a_neg and not a_pos and b_pos and not b_neg):
                shared = a_ents & b_ents
                pairs.append({
                    "entity": ", ".join(list(shared)[:3]),
                    "positive": a.get("headline", "")[:60] if a_pos else b.get("headline", "")[:60],
                    "negative": a.get("headline", "")[:60] if a_neg else b.get("headline", "")[:60],
                })
    return pairs[:5]


def _extract_url(snippet):
    sources = snippet.get("sources", [])
    if sources and isinstance(sources, list) and len(sources) > 0:
        src = sources[0]
        return src.get("url", "") if isinstance(src, dict) else str(src)
    return ""


def generate_brief(date_str=None, top_n=30):
    """Generate structured brief from daily news snippets."""
    from .indexer import DuoNewsDB

    today = _get_date(date_str)
    db = DuoNewsDB()

    # Fetch arXiv papers before scoring (idempotent via content_hash dedup)
    try:
        from .arxiv import fetch_arxiv
        n_arxiv = fetch_arxiv(date_str=today, max_results=30, top_n=10)
        if n_arxiv:
            print(f"[preprocess] arXiv: {n_arxiv} papers added", file=sys.stderr)
    except Exception as e:
        print(f"[preprocess] arXiv fetch skipped: {e}", file=sys.stderr)

    # Load ranked snippets (scored by snippet_scorer)
    try:
        from .snippet_scorer import score_snippets
        ranked = score_snippets(today, db, top_n=top_n)
    except Exception:
        raw = db.get_news_snippets(date=today)
        ranked = [
            {"id": s.get("id"), "date": s.get("date"),
             "section": s.get("section"), "headline": s.get("headline", ""),
             "summary": (s.get("summary") or "")[:120],
             "sources": s.get("sources", []),
             "source_rating": s.get("source_rating", ""),
             "total_score": 0, "matched_domains": []}
            for s in raw
        ][:top_n]

    raw_snips = {s["id"]: s for s in db.get_news_snippets(date=today)}

    arxiv_ids = {s.get("id") for s in ranked}
    arxiv_papers = [
        s for s in raw_snips.values()
        if s.get("section") == "academic-high-impact" and s.get("id") not in arxiv_ids
    ]

    db.close()

    if not ranked and not arxiv_papers:
        print(f"[preprocess] No snippets for {today}", file=sys.stderr)
        return None

    n_scored = len(ranked)  # snapshot before arxiv_papers appended
    for r in ranked:
        full = raw_snips.get(r.get("id"), {})
        r["entities"] = full.get("entities", [])
    n_arxiv_extra = len(arxiv_papers)
    if arxiv_papers:
        for s in arxiv_papers:
            ranked.append({
                "id": s.get("id"), "date": s.get("date"),
                "section": "academic-high-impact",
                "headline": s.get("headline", ""),
                "summary": (s.get("summary") or "")[:120],
                "sources": s.get("sources", []),
                "source_rating": s.get("source_rating", "arxiv"),
                "entities": s.get("entities", []),
                "total_score": -1,
                "matched_domains": ["学术"],
                "cross_source_score": 0,
            })

    tables = {
        "AI/科技": [], "AI营销": [], "中美/AI治理": [],
        "地缘/宏观": [], "政策/法律": [], "arXiv+学术": [], "民生观察": [],
    }
    for s in ranked:
        headline = s.get("headline", "")
        section = s.get("section", "")
        entities = s.get("entities", [])
        summary = s.get("summary", "")
        cat = _classify(headline, section, entities, summary)
        if cat == "arXiv+学术":
            url = _extract_url(s)
            if url and "arxiv.org" not in url:
                cat = _classify(headline, "academic-search", entities, summary)
        secondary = _secondary_classify(headline, section, entities, summary, cat)
        s["_secondary_cat"] = secondary
        tables[cat].append(s)

    candidates = sorted(ranked, key=lambda x: x.get("total_score", 0), reverse=True)
    analysis = []
    for s in candidates[:5]:
        analysis.append({
            "headline": s.get("headline", "").replace("**", "").strip(),
            "score": s.get("total_score", 0),
            "domains": s.get("matched_domains", []),
            "summary": (s.get("summary") or "")[:200],
            "url": _extract_url(s),
        })

    all_ents = []
    for s in ranked:
        all_ents.extend(s.get("entities", []))
    freq = Counter(all_ents)
    rare = [(e, c) for e, c in freq.most_common(30) if c <= 3]
    common = [(e, c) for e, c in freq.most_common(10) if c > 3]

    liv_items = tables.get("民生观察", [])
    liv_topics = {
        "就业": ["就业", "招聘", "灵活用工", "劳动", "失业", "岗位"],
        "教育": ["教育", "学区", "职业", "双减", "高等", "学校"],
        "消费": ["消费", "物价", "零售", "收入", "购买", "价格"],
        "基层治理": ["基层", "社区", "乡村", "县域", "治理", "街道"],
    }
    livelihood = {}
    for topic, kws in liv_topics.items():
        matched = [s for s in liv_items if any(kw in s.get("headline", "") for kw in kws)]
        livelihood[topic] = [
            {"headline": s["headline"][:60], "url": _extract_url(s)}
            for s in matched[:3]
        ]

    # —— Coverage report (compact: operator scans in ≤10s, acts on gaps) ——

    SECTION_ORDER = [
        "AI/科技", "AI营销", "中美/AI治理",
        "地缘/宏观", "政策/法律", "arXiv+学术",
    ]

    def _icon(n):
        if n >= 5:
            return "✅"
        if n >= 1:
            return "⚠️"
        return "❌"

    lines = [
        f"## 📊 覆盖度 — {today}  |  {n_scored}条 + {n_arxiv_extra} arXiv = {len(ranked)}总  |  GitHub: {len([s for s in ranked if s.get('section') == 'github-trending'])} repos",
        "",
        "| 段 | 条数 | 状态 | 行动 |",
        "|----|------|------|------|",
    ]

    gap_sections = []

    for cat in SECTION_ORDER:
        n = len(tables.get(cat, []))
        icon = _icon(n)
        if icon == "✅":
            action = "—"
        elif icon == "⚠️":
            action = "补搜"
            gap_sections.append(cat)
        else:
            action = "**必须补搜**"
            gap_sections.append(cat)
        lines.append(f"| {cat} | {n} | {icon} | {action} |")

    # Livelihood sub-sections
    for topic in ["就业", "教育", "消费", "基层治理"]:
        items = livelihood.get(topic, [])
        n = len(items)
        icon = _icon(n) if n > 0 else "❌"
        action = "补搜" if n == 0 else "—"
        lines.append(f"| 民生·{topic} | {n} | {icon} | {action} |")
        if n == 0:
            gap_sections.append(f"民生·{topic}")

    lines.append("")

    if gap_sections:
        lines.append(f"**需补搜:** {' · '.join(gap_sections)}")
        lines.append("")

    # Top analysis candidates (≤5, one line each)
    if analysis:
        lines.append("**重点候选 (≤5):**")
        for i, c in enumerate(analysis[:5]):
            domains = ", ".join(c["domains"]) if c["domains"] else "综合"
            lines.append(f"  {i+1}. {c['headline'][:80]}  `{domains}`  score={c['score']}")
        lines.append("")

    # Entity highlights (1 line)
    if rare:
        lines.append(f"**罕见实体:** {', '.join(e for e, c in rare[:12])}")
    if common:
        lines.append(f"**高频:** {', '.join(f'{e}({c})' for e, c in common[:6])}")
    lines.append("")

    # Contradictions (compact)
    contradictions = _find_contradictions(ranked)
    if contradictions:
        lines.append("**⚠️ 矛盾信号:**")
        for c in contradictions[:3]:
            lines.append(f"  - {c['entity']}: 📈{c['positive'][:40]} vs 📉{c['negative'][:40]}")
        lines.append("")

    brief = "\n".join(lines)
    DAILY_BRIEF.write_text(brief, encoding="utf-8")
    n_arxiv = n_arxiv_extra
    n_github = len([s for s in ranked if s.get("section") == "github-trending"])
    print(f"[preprocess] {DAILY_BRIEF} ({len(brief)} chars, {len(ranked)} snippets, "
          f"{n_arxiv} arXiv, {n_github} GitHub, {len(gap_sections)} gaps)", file=sys.stderr)
    print(brief)

    return brief


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Preprocess daily news snippets")
    parser.add_argument("--date", help="Date YYYY-MM-DD")
    parser.add_argument("--top", type=int, default=30)
    args = parser.parse_args()
    generate_brief(date_str=args.date, top_n=args.top)

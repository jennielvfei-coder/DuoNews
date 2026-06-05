"""Search-term bandit — ε-Greedy stratified with weekly arm rotation & state persistence.

Production system for the daily news workflow. Two main modes:
    python duonews/search_bandit.py --schedule       → print this week's search plan
    python duonews/search_bandit.py --feedback FILE  → ingest KPI data from a completed report

State: harness/.bandit_state.json (survives session restarts)
Week plan: harness/.bandit_plan.json (this week's search-term schedule, auto-regenerated)
"""

from __future__ import annotations

import argparse, json, math, random, sys
from dataclasses import dataclass, asdict
from datetime import date, timedelta
from pathlib import Path

HARNESS_DIR = Path(__file__).resolve().parent
STATE_PATH = HARNESS_DIR / ".bandit_state.json"
PLAN_PATH = HARNESS_DIR / ".bandit_plan.json"

KPI_WEIGHTS = {
    "inclusion_rate":      0.40,  # selected / returned
    "relevance_hit_rate":  0.30,  # domain-related / returned
    "cross_source_rate":   0.15,  # multi-source / selected
    "token_efficiency":    0.15,  # 1 / (tokens / selected), normalized
}

# ── Arm with persistence ────────────────────────────────────────────────────

@dataclass
class SearchArm:
    query: str
    section: str                     # template section
    status: str = "stable"           # stable | exploring
    n: int = 0
    inclusion_total: float = 0.0
    relevance_total: float = 0.0
    cross_source_total: float = 0.0
    token_efficiency_total: float = 0.0
    avg_score: float = 0.0
    last_seen: str = ""              # YYYY-MM-DD

    def composite_score(self) -> float:
        if self.n == 0:
            return 0.0
        return (
            KPI_WEIGHTS["inclusion_rate"] * (self.inclusion_total / self.n)
            + KPI_WEIGHTS["relevance_hit_rate"] * (self.relevance_total / self.n)
            + KPI_WEIGHTS["cross_source_rate"] * (self.cross_source_total / self.n)
            + KPI_WEIGHTS["token_efficiency"] * (self.token_efficiency_total / self.n)
        )

    def update(self, kpis: dict[str, float]):
        self.n += 1
        self.inclusion_total += kpis.get("inclusion_rate", 0)
        self.relevance_total += kpis.get("relevance_hit_rate", 0)
        self.cross_source_total += kpis.get("cross_source_rate", 0)
        self.token_efficiency_total += kpis.get("token_efficiency", 0)
        self.avg_score = self.composite_score()
        self.last_seen = date.today().isoformat()

    def to_dict(self) -> dict:
        d = asdict(self)
        d["avg_score"] = round(self.composite_score(), 4)
        return d

    @staticmethod
    def from_dict(d: dict) -> "SearchArm":
        return SearchArm(**{k: d.get(k) for k in [
            "query", "section", "status", "n", "inclusion_total",
            "relevance_total", "cross_source_total", "token_efficiency_total",
            "avg_score", "last_seen"
        ] if k in d})


# ── Default arms catalogue ──────────────────────────────────────────────────

DEFAULT_ARMS: list[SearchArm] = [
    # AI/Tech (30% quota — must be diverse: not all chips)
    SearchArm(query="AI model LLM agent launch breakthrough", section="AI/Tech"),
    SearchArm(query="chip semiconductor TSMC NVIDIA foundry Intel", section="AI/Tech"),
    SearchArm(query="embodied AI robot humanoid world model", section="AI/Tech"),
    SearchArm(query="agentic workflow multi-agent coordination", section="AI/Tech"),
    SearchArm(query="AI safety alignment interpretability benchmark", section="AI/Tech"),
    SearchArm(query="AI application product launch enterprise SaaS 2026", section="AI/Tech"),
    SearchArm(query="AI education healthcare medical diagnosis deployment", section="AI/Tech"),
    # AI Marketing (10%)
    SearchArm(query="AI advertising content marketing ecommerce", section="AI Marketing"),
    SearchArm(query="brand AI tool personalization consumer generative", section="AI Marketing"),
    # US-China (12%)
    SearchArm(query="China US chip export control technology policy", section="US-China-AI-Governance"),
    SearchArm(query="AI governance regulation policy framework global", section="US-China-AI-Governance"),
    # Geopolitics (12%)
    SearchArm(query="geopolitics Middle East Iran oil energy market", section="Geopolitics-Macro"),
    SearchArm(query="Taiwan South China Sea defense military NATO", section="Geopolitics-Macro"),
    SearchArm(query="Federal Reserve ECB rate hike inflation CPI PCE", section="Geopolitics-Macro"),
    # Policy/Law (10%)
    SearchArm(query="China AI law data privacy regulation compliance", section="Policy/Law"),
    # arXiv/academic (8%)
    SearchArm(query="multi-agent causal inference reasoning preprint 2026", section="arXiv"),
    # livelihood (8%)
    SearchArm(query="China employment education consumption livelihood Zhejiang", section="livelihood"),
]

# Exploring pool — rotated weekly from these topic areas
EXPLORE_TEMPLATES = [
    ("AI health longevity drug discovery protein folding", "AI/Tech"),
    ("quantum computing chip error correction qubit 2026", "AI/Tech"),
    ("cybersecurity critical infrastructure AI defense threat", "Policy/Law"),
    ("autonomous driving EV battery supply chain China", "Geopolitics-Macro"),
    ("AI creative writing literature award media journalism", "AI Marketing"),
    ("space economy satellite Starship orbital launch 2026", "Geopolitics-Macro"),
    ("carbon capture climate geoengineering energy transition", "Policy/Law"),
    ("neuroscience brain interface cognitive enhancement research", "AI/Tech"),
    ("AI music video game content generation entertainment", "AI Marketing"),
    ("rare earth mineral lithium supply chain BRICS", "Geopolitics-Macro"),
    ("digital twin smart city urban infrastructure IoT", "Geopolitics-Macro"),
    ("AI legal regulatory compliance fintech legaltech", "Policy/Law"),
    # Non-chip AI explore — to balance the chip-heavy stable pool
    ("generative AI video image creation tool startup valuation", "AI/Tech"),
    ("AI coding assistant developer productivity tool launch 2026", "AI/Tech"),
    ("AI scientific discovery research lab automation Nature", "AI/Tech"),
    ("brain computer interface neural implant clinical trial 2026", "AI/Tech"),
]


# ── State persistence ──────────────────────────────────────────────────────

def load_state() -> dict[str, SearchArm]:
    """Load arm states from disk. Falls back to defaults if missing/corrupt."""
    if STATE_PATH.exists():
        try:
            data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            arms = {}
            for a_dict in data.get("arms", []):
                arm = SearchArm.from_dict(a_dict)
                arms[arm.query] = arm
            if arms:
                return arms
        except (json.JSONDecodeError, KeyError):
            pass
    return {a.query: a for a in DEFAULT_ARMS}


def save_state(arms: dict[str, SearchArm]):
    """Persist arm states to disk."""
    data = {
        "updated": date.today().isoformat(),
        "arms": [a.to_dict() for a in arms.values()],
    }
    STATE_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# ── ε-Greedy stratified selection ──────────────────────────────────────────

class GreedyBandit:
    """ε-Greedy with stratified exploration (variant-rephrase + new-topic)."""

    def __init__(self, arms: dict[str, SearchArm], epsilon: float = 0.30):
        self.arms = arms
        self.epsilon = epsilon
        self.day_count = 0

    @property
    def stable(self) -> list[SearchArm]:
        return [a for a in self.arms.values() if a.status == "stable"]

    @property
    def exploring(self) -> list[SearchArm]:
        return [a for a in self.arms.values() if a.status == "exploring"]

    def select(self, n: int, seed: int | None = None) -> list[str]:
        """Pick n search terms for today. Returns list of query strings."""
        rng = random.Random(seed)
        self.day_count += 1

        n_explore = max(1, math.floor(n * self.epsilon))
        half = n_explore // 2

        chosen: list[str] = []

        # (a) variant-rephrase: top stable arms (already proven) — rephrase opportunity
        variants = sorted(self.stable, key=lambda a: a.avg_score, reverse=True)
        pool = [a.query for a in variants[:max(3, half * 2)]]
        rng.shuffle(pool)
        chosen.extend(pool[:half])

        # (b) new-topic: randomly from exploring pool
        explore_pool = [a.query for a in self.exploring]
        if explore_pool:
            sample = rng.sample(explore_pool, min(half, len(explore_pool)))
            chosen.extend(sample)

        # Fill remaining with top-scoring stable arms (exploit)
        ranked = sorted(self.stable, key=lambda a: a.avg_score, reverse=True)
        for a in ranked:
            if a.query not in chosen and len(chosen) < n:
                chosen.append(a.query)

        return chosen[:n]

    def update(self, query: str, kpis: dict[str, float]):
        if query in self.arms:
            self.arms[query].update(kpis)

    def add_explore_arm(self, query: str, section: str = "AI/Tech"):
        """Add or activate an exploration arm."""
        if query in self.arms:
            self.arms[query].status = "exploring"
        else:
            self.arms[query] = SearchArm(query=query, section=section, status="exploring")

    def deprecate_arm(self, query: str):
        """Mark a persistently low-performing arm as deprecated."""
        if query in self.arms:
            self.arms[query].status = "deprecated"


# ── Weekly schedule generation ──────────────────────────────────────────────

def rotate_explore_arms(bandit: GreedyBandit, week_number: int, n_new: int = 3):
    """Rotate the exploring pool: pick N new topics from EXPLORE_TEMPLATES.

    Uses week_number to deterministically cycle through the template list.
    Deprecated exploring arms that were never promoted to stable.
    """
    rng = random.Random(week_number)
    candidates = EXPLORE_TEMPLATES.copy()
    rng.shuffle(candidates)

    # Deprecate exploring arms that have been tried ≥2 times with low score
    for arm in bandit.exploring:
        if arm.n >= 2 and arm.avg_score < 0.25:
            bandit.deprecate_arm(arm.query)

    # Add new exploring arms (skip if already exists)
    for query, section in candidates:
        if query not in bandit.arms:
            bandit.add_explore_arm(query, section)
            if sum(1 for a in bandit.exploring if a.n == 0) >= n_new:
                break

    # Ensure we have at least 4 exploring arms
    added = 0
    for query, section in candidates:
        if query not in bandit.arms:
            bandit.add_explore_arm(query, section)
            added += 1
            if added >= n_new:
                break


def generate_weekly_plan(bandit: GreedyBandit, picks_per_day: int = 8,
                          seed: int | None = None) -> dict:
    """Generate this week's search plan (7 days)."""
    today = date.today()
    week_num = int(today.strftime("%W"))

    # Rotate exploration pool based on week number
    rotate_explore_arms(bandit, week_num)

    # ε decay based on total arm trials
    total_trials = sum(a.n for a in bandit.arms.values())
    if total_trials < 50:
        bandit.epsilon = 0.30
    elif total_trials < 150:
        bandit.epsilon = 0.15
    else:
        bandit.epsilon = 0.08

    plan = {
        "generated": today.isoformat(),
        "week": week_num,
        "epsilon": bandit.epsilon,
        "total_trials": total_trials,
        "n_stable": len(bandit.stable),
        "n_exploring": len(bandit.exploring),
        "n_deprecated": len([a for a in bandit.arms.values() if a.status == "deprecated"]),
        "days": [],
    }

    for dow in range(7):
        day = today + timedelta(days=dow)
        seed_val = (week_num * 100 + dow) if seed is None else seed + dow
        picks = bandit.select(picks_per_day, seed=seed_val)
        plan["days"].append({
            "date": day.strftime("%A %Y-%m-%d"),
            "picks": picks,
            "picks_explore": [q for q in picks if q in [
                a.query for a in bandit.exploring
            ]],
        })

    # Save plan
    PLAN_PATH.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    save_state(bandit.arms)
    return plan


# ── Feedback ingestion ─────────────────────────────────────────────────────

def ingest_feedback(report_date: str, kpi_map: dict[str, dict[str, float]]):
    """Ingest KPI data from a completed daily report.

    kpi_map: {query: {inclusion_rate: 0.4, relevance_hit_rate: 0.6, ...}, ...}
    """
    arms = load_state()
    bandit = GreedyBandit(arms)

    for query, kpis in kpi_map.items():
        bandit.update(query, kpis)

    save_state(bandit.arms)

    # Promote exploring arms that have n ≥ 3 and avg_score ≥ top-stable median
    if bandit.stable:
        stable_median = sorted([a.avg_score for a in bandit.stable])[len(bandit.stable) // 2]
        for arm in bandit.exploring:
            if arm.n >= 3 and arm.avg_score >= stable_median:
                arm.status = "stable"
                print(f"[bandit] Promoted '{arm.query}' to stable (score={arm.avg_score:.3f} >= {stable_median:.3f})",
                      file=sys.stderr)

    save_state(bandit.arms)


def derive_kpis_from_snippets(snippets: list[dict], query: str,
                               n_returned: int = 20) -> dict[str, float]:
    """Derive approximate KPI values from real snippet data for a given search query.

    Used when explicit per-query KPI data isn't available.
    """
    matched = [s for s in snippets if any(
        kw.lower() in (s.get("headline","")+s.get("summary","")).lower()
        for kw in query.lower().split()[:5]
    )]
    n_rel = max(1, len(matched))

    # Selected: snippets with source_rating or in database
    n_selected = sum(1 for s in matched if s.get("source_rating", "") != "")
    if n_selected == 0:
        n_selected = max(1, len(matched) // 3)  # approximation

    # Domain-related
    domain_sections = {"AI/Tech","AI Marketing","arXiv","US-China-AI-Governance",
                       "academic-high-impact","academic-search","Geopolitics-Macro"}
    n_domain = sum(1 for s in matched if s.get("section","") in domain_sections)

    # Cross-source: count distinct URLs per matched snippet
    n_multisource = 0
    for s in matched[:n_selected]:
        sources = s.get("sources", [])
        if sources and isinstance(sources, list) and len(sources) >= 2:
            n_multisource += 1

    tok_per_item = 800 if n_selected == 0 else (n_returned * 500 / max(1, n_selected))
    tok_eff = 1.0 / max(1, tok_per_item / 200)  # normalize to ~0-1 scale

    return {
        "inclusion_rate": n_selected / max(1, n_rel),
        "relevance_hit_rate": n_domain / max(1, n_rel),
        "cross_source_rate": n_multisource / max(1, n_selected) if n_selected > 0 else 0,
        "token_efficiency": min(1.0, tok_eff),
    }


# ── CLI ─────────────────────────────────────────────────────────────────────

def cmd_schedule(args):
    """Generate and display this week's search plan."""
    arms = load_state()
    bandit = GreedyBandit(arms)

    # Check if today's plan already exists
    today = date.today().isoformat()
    if PLAN_PATH.exists():
        try:
            plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
            if plan.get("generated") == today:
                print(json.dumps(plan, ensure_ascii=False, indent=2))
                return
        except (json.JSONDecodeError, KeyError):
            pass

    picks_per_day = getattr(args, "picks", 8)
    plan = generate_weekly_plan(bandit, picks_per_day=picks_per_day)

    # Print summary header
    print(f"\n{'='*60}", file=sys.stderr)
    print(f"  Week {plan['week']} Search Plan — ε={plan['epsilon']:.2f}, "
          f"trials={plan['total_trials']}", file=sys.stderr)
    print(f"  Stable: {plan['n_stable']} | Exploring: {plan['n_exploring']} | "
          f"Deprecated: {plan['n_deprecated']}", file=sys.stderr)
    print(f"{'='*60}\n", file=sys.stderr)

    for d in plan["days"]:
        print(f"  {d['date']}", file=sys.stderr)
        for i, q in enumerate(d["picks"]):
            marker = "🆕" if q in d["picks_explore"] else "  "
            arm = bandit.arms.get(q)
            score = f"score={arm.avg_score:.3f} n={arm.n}" if arm else ""
            print(f"    {marker} [{i+1:>2}] {q[:55]:<55} {score}", file=sys.stderr)
        print(file=sys.stderr)

    print(json.dumps(plan, ensure_ascii=False, indent=2))


def cmd_feedback(args):
    """Ingest KPI data from a JSON file or date."""
    if args.json_file:
        data = json.loads(Path(args.json_file).read_text(encoding="utf-8"))
        kpi_map = data if isinstance(data, dict) else {}
        report_date = data.get("date", date.today().isoformat())
    elif args.date:
        # Try loading from DuoNewsDB and deriving KPIs
        try:
            from duonews.indexer import DuoNewsDB
            db = DuoNewsDB()
            snippets = db.get_news_snippets(date=args.date)
            db.close()
        except Exception as e:
            print(f"[bandit] Cannot load snippets: {e}", file=sys.stderr)
            sys.exit(1)

        if not snippets:
            print(f"[bandit] No snippets for {args.date}", file=sys.stderr)
            sys.exit(1)

        arms = load_state()
        kpi_map = {}
        for arm in arms.values():
            if arm.status != "deprecated":
                kpi_map[arm.query] = derive_kpis_from_snippets(snippets, arm.query)
        report_date = args.date
    else:
        print("Provide --json-file or --date for feedback ingestion", file=sys.stderr)
        sys.exit(1)

    ingest_feedback(report_date, kpi_map)
    print(f"[bandit] Feedback ingested for {report_date}: {len(kpi_map)} arms updated", file=sys.stderr)


def cmd_leaderboard(args):
    """Print current arm leaderboard."""
    arms = load_state()
    ranked = sorted(arms.values(), key=lambda a: a.avg_score, reverse=True)
    top_n = getattr(args, "top", 10)

    print(f"\n{'='*80}", file=sys.stderr)
    print(f"  {'#':>3} | {'Query':<55} | {'Section':<28} | {'Status':<12} | {'n':>3} | {'Score':>6}", file=sys.stderr)
    print(f"  {'-'*3}-|-{'-'*55}-|-{'-'*28}-|-{'-'*12}-|-{'-'*3}-|-{'-'*6}", file=sys.stderr)
    for i, a in enumerate(ranked[:top_n]):
        print(f"  {i+1:>3} | {a.query[:55]:<55} | {a.section:<28} | {a.status:<12} | {a.n:>3} | {a.avg_score:>.3f}",
              file=sys.stderr)

    print(f"\n  Total arms: {len(arms)} | Stable: {len([a for a in arms.values() if a.status=='stable'])} | "
          f"Exploring: {len([a for a in arms.values() if a.status=='exploring'])} | "
          f"Deprecated: {len([a for a in arms.values() if a.status=='deprecated'])}", file=sys.stderr)
    print(f"{'='*80}\n", file=sys.stderr)

    # Output JSON
    print(json.dumps([a.to_dict() for a in ranked[:top_n]], ensure_ascii=False, indent=2))


def cmd_simulate(args):
    """Run quick simulation (from old module, for comparison)."""
    from duonews.search_bandit import run_simulation as _sim
    result = _sim(n_days=args.n_days, picks_per_day=args.picks)
    days = result.get("days", [])
    wins = sum(1 for d in days if d["score_a"] > d["score_c"])
    print(f"ε-Greedy wins: {wins}/{len(days)} (cumulative ε-Greedy={sum(d['score_a'] for d in days):.2f} vs "
          f"Thompson={sum(d['score_c'] for d in days):.2f})")


# ── Entry ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search-term bandit — ε-Greedy stratified")
    sub = parser.add_subparsers(dest="cmd", help="Command")

    p_sched = sub.add_parser("schedule", help="Generate this week's search plan")
    p_sched.add_argument("--picks", type=int, default=8, help="Picks per day")

    p_fb = sub.add_parser("feedback", help="Ingest KPI data")
    p_fb.add_argument("--date", help="Date for auto-deriving KPIs from DB")
    p_fb.add_argument("--json-file", help="JSON file with manual KPI data")

    p_lb = sub.add_parser("leaderboard", help="Print arm leaderboard")
    p_lb.add_argument("--top", type=int, default=10)

    p_sim = sub.add_parser("simulate", help="Run simulation comparison")
    p_sim.add_argument("--n-days", type=int, default=30)
    p_sim.add_argument("--picks", type=int, default=8)

    args = parser.parse_args()

    if args.cmd == "schedule":
        cmd_schedule(args)
    elif args.cmd == "feedback":
        cmd_feedback(args)
    elif args.cmd == "leaderboard":
        cmd_leaderboard(args)
    elif args.cmd == "simulate":
        cmd_simulate(args)
    else:
        # Default: show schedule + leaderboard
        print("[bandit] No command specified. Showing schedule + leaderboard.\n", file=sys.stderr)
        cmd_schedule(args)
        print("\n", file=sys.stderr)
        cmd_leaderboard(args)

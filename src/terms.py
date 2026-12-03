"""Candidate model terms, fixed before exploring the data (guide section 3.3, ANALYSIS_PLAN.md).

The 18 terms follow the guide's candidate specification. Log carat and the three quality
scores are centred before they are squared or multiplied: OLS predictions are unchanged, and
each main effect becomes the effect for an average diamond (guide section 7.4). Every centring
mean is learned from the training data of the fit that uses it, never from the full dataset.

Run ``venv/bin/python -m src.terms`` from the repo root to print the terms and check them.
"""
import hashlib
import json
from dataclasses import asdict, dataclass

from src.data import CLARITY_ORDER, COLOR_ORDER, CUT_ORDER


@dataclass(frozen=True)
class Term:
    """One column of the score model's design matrix."""

    name: str
    guide_name: str  # the name in the guide's section 3.3 table
    formula: str
    block: str  # terms tested together in one joint test (guide section 13.3)
    parents: tuple[str, ...] = ()  # main effects that must stay in any model with this term


# Quality scores follow Appendix A: the worst grade scores 1.
QUALITY_ORDERS = {"cut": CUT_ORDER, "color": COLOR_ORDER, "clarity": CLARITY_ORDER}

CANDIDATE_TERMS = (
    Term("log_carat_c", "log_carat", "log(carat) - training mean", "carat"),
    Term("log_carat_c_sq", "log_carat_sq", "log_carat_c ** 2", "carat", ("log_carat_c",)),
    Term("log_volume", "log_volume", "log(x * y * z)", "volume"),
    Term("aspect_xy", "aspect_xy", "x / y", "shape"),
    Term("depth_c", "depth_c", "depth - training mean", "depth"),
    Term("depth_c_sq", "depth_c_sq", "depth_c ** 2", "depth", ("depth_c",)),
    Term("table_c", "table_c", "table - training mean", "table"),
    Term("table_c_sq", "table_c_sq", "table_c ** 2", "table", ("table_c",)),
    Term("cut_c", "cut_score", "cut score (Fair=1 ... Ideal=5) - training mean", "cut"),
    Term("cut_c_sq", "cut_score_sq", "cut_c ** 2", "cut", ("cut_c",)),
    Term("color_c", "color_score", "color score (J=1 ... D=7) - training mean", "color"),
    Term("color_c_sq", "color_score_sq", "color_c ** 2", "color", ("color_c",)),
    Term("clarity_c", "clarity_score", "clarity score (I1=1 ... IF=8) - training mean", "clarity"),
    Term("clarity_c_sq", "clarity_score_sq", "clarity_c ** 2", "clarity", ("clarity_c",)),
    Term("carat_x_cut", "carat_x_cut", "log_carat_c * cut_c", "carat_x_quality", ("log_carat_c", "cut_c")),
    Term("carat_x_color", "carat_x_color", "log_carat_c * color_c", "carat_x_quality", ("log_carat_c", "color_c")),
    Term(
        "carat_x_clarity",
        "carat_x_clarity",
        "log_carat_c * clarity_c",
        "carat_x_quality",
        ("log_carat_c", "clarity_c"),
    ),
    Term("table_x_cut", "table_x_cut", "table_c * cut_c", "table_x_cut", ("table_c", "cut_c")),
)

# SHA-256 of the list above as fixed in ANALYSIS_PLAN.md on 3 December 2026. A deliberate
# change to the terms updates it and gets an entry in DECISIONS.md.
LOCKED_FINGERPRINT = "5e05aa3078efda7804c5f2da55f4b070473981e6624d6e20e17f08d6f6dd8879"

# Blocks in model order; each is one joint test in the Holm family (ANALYSIS_PLAN.md section 7).
# Blocks group terms for testing only: selection follows the hierarchy rule term by term.
TEST_BLOCKS = {
    block: [t.name for t in CANDIDATE_TERMS if t.block == block]
    for block in dict.fromkeys(t.block for t in CANDIDATE_TERMS)
}

# One-hot benchmark (guide sections 3.3 and 7.3): each grade gets a dummy column against its
# worst grade, and the interactions are formed with every dummy column.
BENCHMARK_REFERENCE = {quality: order[0] for quality, order in QUALITY_ORDERS.items()}
_SCORE_TO_GRADE = {"cut_c": "cut", "color_c": "color", "clarity_c": "clarity"}


def _dummy_columns(quality: str) -> list[str]:
    order = QUALITY_ORDERS[quality]
    return [f"{quality}_{grade.replace(' ', '_')}" for grade in order[1:]]


def benchmark_terms() -> dict[str, list[str]]:
    """Conceptual terms of the one-hot benchmark, each mapped to its design-matrix columns.

    Each conceptual term enters or leaves a model with all of its columns (guide section 9.2).
    """
    numeric_blocks = ("carat", "volume", "shape", "depth", "table")
    terms = {t.name: [t.name] for t in CANDIDATE_TERMS if t.block in numeric_blocks}
    for quality in QUALITY_ORDERS:
        terms[quality] = _dummy_columns(quality)
    for quality in QUALITY_ORDERS:
        terms[f"carat_x_{quality}"] = [f"log_carat_c:{col}" for col in _dummy_columns(quality)]
    terms["table_x_cut"] = [f"table_c:{col}" for col in _dummy_columns("cut")]
    return terms


def benchmark_parents() -> dict[str, tuple[str, ...]]:
    """Main effects of each benchmark conceptual term; a grade's dummy group replaces its score."""
    parents = {name: () for name in benchmark_terms()}
    for t in CANDIDATE_TERMS:
        if t.name in parents:
            parents[t.name] = tuple(_SCORE_TO_GRADE.get(p, p) for p in t.parents)
    return parents


def score_model_counts() -> tuple[int, int]:
    """Conceptual terms and estimated coefficients (intercept included) of the score model."""
    return len(CANDIDATE_TERMS), len(CANDIDATE_TERMS) + 1


def benchmark_counts() -> tuple[int, int]:
    """Conceptual terms and estimated coefficients (intercept included) of the one-hot benchmark."""
    terms = benchmark_terms()
    return len(terms), sum(len(cols) for cols in terms.values()) + 1


def _missing(selected: list[str], parents: dict[str, tuple[str, ...]]) -> dict[str, list[str]]:
    unknown = [name for name in selected if name not in parents]
    if unknown:
        raise ValueError(f"not candidate terms: {unknown}")
    chosen = set(selected)
    gaps = {name: [p for p in parents[name] if p not in chosen] for name in selected}
    return {name: missing for name, missing in gaps.items() if missing}


def missing_parents(selected: list[str]) -> dict[str, list[str]]:
    """Score-model terms in ``selected`` whose main effects are absent, mapped to the missing ones.

    An empty result means every square and interaction keeps its main effects
    (guide sections 7.4 and 9.2).
    """
    return _missing(selected, {t.name: t.parents for t in CANDIDATE_TERMS})


def benchmark_missing_parents(selected: list[str]) -> dict[str, list[str]]:
    """The same hierarchy check for the one-hot benchmark, on its conceptual terms."""
    return _missing(selected, benchmark_parents())


def fingerprint() -> str:
    """SHA-256 of every term's name, guide name, formula, block and parents, in list order."""
    payload = json.dumps([asdict(t) for t in CANDIDATE_TERMS], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def check() -> None:
    """Raise if the terms differ from the locked list, break the hierarchy or change the counts."""
    if fingerprint() != LOCKED_FINGERPRINT:
        raise ValueError(
            "the term list differs from the one fixed in ANALYSIS_PLAN.md "
            f"(fingerprint {fingerprint()}, locked {LOCKED_FINGERPRINT})"
        )
    names = [t.name for t in CANDIDATE_TERMS]
    seen: set[str] = set()
    for t in CANDIDATE_TERMS:
        early = [p for p in t.parents if p not in seen]
        if early:
            raise ValueError(f"{t.name} is listed before its main effects {early}")
        seen.add(t.name)
    if missing_parents(names) or benchmark_missing_parents(list(benchmark_terms())):
        raise ValueError("a full model breaks the hierarchy rule")
    if score_model_counts() != (18, 19):
        raise ValueError(f"score model counts are {score_model_counts()}, expected (18, 19)")
    if benchmark_counts() != (15, 47):
        raise ValueError(f"benchmark counts are {benchmark_counts()}, expected (15, 47)")
    if len(TEST_BLOCKS) != 10:
        raise ValueError(f"expected 10 test blocks, found {len(TEST_BLOCKS)}")


if __name__ == "__main__":
    check()
    width = max(len(t.name) for t in CANDIDATE_TERMS)
    for i, t in enumerate(CANDIDATE_TERMS, start=1):
        print(f"{i:>2}  {t.name:<{width}}  {t.block:<15}  {t.formula}")
    terms, coefs = score_model_counts()
    bench_terms, bench_coefs = benchmark_counts()
    print(f"\nScore model: {terms} terms, {coefs} coefficients with the intercept")
    print(f"One-hot benchmark: {bench_terms} terms, {bench_coefs} coefficients with the intercept")
    print(f"Test blocks ({len(TEST_BLOCKS)}): {', '.join(TEST_BLOCKS)}")
    print(f"Fingerprint: {fingerprint()}")
    print("All checks passed.")

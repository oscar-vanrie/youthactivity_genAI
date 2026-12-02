"""
Evalueert de zoekfunctie met een handmatig gelabelde testset.

Metrics:
- Hit@k: zit er minstens één relevant spel in de top k?
- MRR: hoe hoog staat het eerste relevante spel gemiddeld?
- Precision@k, Recall@k en nDCG@k: beoordelen ook meerdere relevante spellen.
- Filter compliance@k: controleert leeftijds- en terreineisen op opgehaalde resultaten.

Gebruik vanuit de rootmap:
    python -m src.rag.evaluate
"""

import json
import math

from .config import EVAL_PATH, UNKNOWN_AGE, USE_HYBRID
from .search import search_games


def _passes_filters(metadata: dict, filters: dict) -> bool:
    """Controleer onafhankelijk of een resultaat aan de gevraagde filters voldoet."""
    min_age = filters.get("min_age")
    max_age = filters.get("max_age")
    if min_age is not None or max_age is not None:
        game_min = metadata.get("min_age", UNKNOWN_AGE)
        game_max = metadata.get("max_age", UNKNOWN_AGE)
        if game_min < 0:
            return False
        if filters.get("strict_age", True):
            if min_age is not None and game_min < min_age:
                return False
            if max_age is not None and game_max > max_age:
                return False
        elif (
            (min_age is not None and game_max < min_age)
            or (max_age is not None and game_min > max_age)
        ):
            return False

    terrein = filters.get("terrein")
    if terrein and terrein.lower() not in metadata.get("terrein", "").lower():
        return False
    return True


def _ndcg(urls: list[str], relevant: set[str], k: int) -> float:
    """Bereken nDCG@k met binaire relevantieoordelen."""
    dcg = sum(
        1 / math.log2(rank + 2)
        for rank, url in enumerate(urls[:k])
        if url in relevant
    )
    ideal_count = min(len(relevant), k)
    ideal_dcg = sum(1 / math.log2(rank + 2) for rank in range(ideal_count))
    return dcg / ideal_dcg if ideal_dcg else 0.0


def evaluate(k: int = 3) -> dict[str, float]:
    with open(EVAL_PATH, encoding="utf-8") as f:
        eval_set = json.load(f)

    if k < 1:
        raise ValueError("k moet minstens 1 zijn.")
    if not eval_set:
        raise ValueError("De evaluatieset is leeg.")

    modus = "hybride (semantisch + BM25)" if USE_HYBRID else "alleen semantisch"
    print(f"Modus: {modus}\n")
    print(f"{'Query':<42} {'Hit':>4} {'RR':>6} {'Recall':>7} {'nDCG':>7}")
    print("-" * 70)

    hit_count = 0
    reciprocal_ranks = 0.0
    precisions = 0.0
    recalls = 0.0
    ndcgs = 0.0
    filtered_queries = 0
    checked_results = 0
    filter_violations = 0

    for item in eval_set:
        relevant = set(item["relevant_urls"])
        filters = item.get("filters", {})
        results = search_games(item["query"], k=k, **filters)
        urls = [r["source_url"] for r in results]

        ranks = [i for i, url in enumerate(urls) if url in relevant]
        hit = bool(ranks)
        rr = 1 / (ranks[0] + 1) if hit else 0.0
        relevant_found = len(set(urls) & relevant)
        recall = relevant_found / len(relevant) if relevant else 0.0
        precision = relevant_found / k
        ndcg = _ndcg(urls, relevant, k)

        hit_count += hit
        reciprocal_ranks += rr
        precisions += precision
        recalls += recall
        ndcgs += ndcg

        if filters:
            filtered_queries += 1
            for result in results:
                checked_results += 1
                if not _passes_filters(result["metadata"], filters):
                    filter_violations += 1

        print(
            f"{item['query'][:42]:<42} {'ja' if hit else 'nee':>4} "
            f"{rr:>6.2f} {recall:>7.2f} {ndcg:>7.2f}"
        )

    n = len(eval_set)
    scores = {
        f"Hit@{k}": hit_count / n,
        "MRR": reciprocal_ranks / n,
        f"Precision@{k}": precisions / n,
        f"Recall@{k}": recalls / n,
        f"nDCG@{k}": ndcgs / n,
    }
    if checked_results:
        scores[f"Filter compliance@{k}"] = (
            checked_results - filter_violations
        ) / checked_results

    print("-" * 70)
    for name, value in scores.items():
        print(f"{name}: {value:.3f}")
    if filtered_queries:
        print(
            f"Filtercontrole: {filter_violations} overtredingen bij "
            f"{checked_results} resultaten uit {filtered_queries} gefilterde queries."
        )
    return scores


if __name__ == "__main__":
    evaluate(k=3)
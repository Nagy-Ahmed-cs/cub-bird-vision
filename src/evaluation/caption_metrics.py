"""Captioning metrics: corpus BLEU-1..4 and ROUGE-L, each caption against all its references.

Captions and references are the cleaned, space-separated strings from
src/data/captions.py (lower-case, no punctuation), so no further tokenization
is needed. The definitions follow the COCO caption evaluation:

    BLEU-n   Papineni et al. 2002, corpus level: clipped n-gram counts summed over
             all captions, geometric mean of the 1..n precisions, brevity penalty
             against the reference length closest to each caption's length.
    ROUGE-L  Lin 2004: longest common subsequence with each reference; the best
             precision and the best recall are combined into an F-score with
             beta = 1.2, then averaged over captions.

    from src.evaluation.caption_metrics import caption_scores
    caption_scores(["a red bird"], [["a small red bird", "this bird is red"]])
"""

import math
from collections import Counter


def _ngrams(words, n):
    return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))


def corpus_bleu(hypotheses, references, max_n=4):
    """{"bleu1": ..., "bleu4": ...} for lists of strings / lists of reference strings."""
    matches, totals = [0] * max_n, [0] * max_n
    hyp_len = ref_len = 0
    for hyp, refs in zip(hypotheses, references):
        h, rs = hyp.split(), [r.split() for r in refs]
        hyp_len += len(h)
        # closest reference length; ties go to the shorter one
        ref_len += min((abs(len(r) - len(h)), len(r)) for r in rs)[1]
        for n in range(1, max_n + 1):
            counts = _ngrams(h, n)
            max_ref = Counter()
            for r in rs:
                max_ref |= _ngrams(r, n)
            matches[n - 1] += sum(min(c, max_ref[g]) for g, c in counts.items())
            totals[n - 1] += max(len(h) - n + 1, 0)

    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / max(hyp_len, 1))
    scores, log_sum = {}, 0.0
    for n in range(1, max_n + 1):
        p = matches[n - 1] / totals[n - 1] if totals[n - 1] else 0.0
        log_sum += math.log(p) if p > 0 else float("-inf")
        scores[f"bleu{n}"] = bp * math.exp(log_sum / n) if log_sum > float("-inf") else 0.0
    return scores


def _lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(hypothesis, references, beta=1.2):
    h = hypothesis.split()
    if not h:
        return 0.0
    precision = recall = 0.0
    for ref in references:
        r = ref.split()
        lcs = _lcs(h, r)
        precision = max(precision, lcs / len(h))
        recall = max(recall, lcs / len(r) if r else 0.0)
    if precision == 0 or recall == 0:
        return 0.0
    return (1 + beta ** 2) * precision * recall / (recall + beta ** 2 * precision)


def caption_scores(hypotheses, references):
    """BLEU-1..4 and ROUGE-L (all in [0, 1]) plus the mean caption length in words."""
    scores = corpus_bleu(hypotheses, references)
    scores["rouge_l"] = sum(rouge_l(h, r) for h, r in zip(hypotheses, references)) / len(hypotheses)
    scores["length"] = sum(len(h.split()) for h in hypotheses) / len(hypotheses)
    return scores


def most_frequent_caption_baseline(train_captions, references):
    """Scores of one fixed caption, the most frequent train caption, for every image.

    It looks at no image. A model should beat it clearly; a large share of the
    test references are generic template sentences (caption audit, section 9).
    """
    caption = Counter(c for cs in train_captions.values() for c in cs).most_common(1)[0][0]
    return caption, caption_scores([caption] * len(references), references)


def format_scores(scores):
    return (" | ".join(f"BLEU-{n} {scores[f'bleu{n}'] * 100:.2f}" for n in range(1, 5))
            + f" | ROUGE-L {scores['rouge_l'] * 100:.2f} | length {scores['length']:.1f}")

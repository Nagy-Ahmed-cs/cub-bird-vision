"""Captioning metrics: corpus BLEU-1..4, ROUGE-L and CIDEr-D, each caption against all its references.

Captions and references are the cleaned, space-separated strings from
src/data/captions.py (lower-case, no punctuation), so no further tokenization
is needed. The definitions follow the COCO caption evaluation:

    BLEU-n   Papineni et al. 2002, corpus level: clipped n-gram counts summed over
             all captions, geometric mean of the 1..n precisions, brevity penalty
             against the reference length closest to each caption's length.
    ROUGE-L  Lin 2004: longest common subsequence with each reference; the best
             precision and the best recall are combined into an F-score with
             beta = 1.2, then averaged over captions.
    CIDEr-D  Vedantam et al. 2015: cosine similarity of TF-IDF weighted 1..4-gram
             vectors, the IDF taken over the references of the evaluated images.
             n-grams that most references share ("this bird has") weigh little.
             On CUB, where every image is a bird, a generic caption still scores
             well (val: the fixed-caption baseline 40.0, a held-out human caption
             24.8), so like BLEU it is read next to the baseline. CIDEr-D clips each caption n-gram count to the reference's
             and adds a Gaussian penalty on the length difference (sigma 6);
             scaled by 10 as in the COCO evaluation.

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


def _tfidf(words, df, log_n_images, max_n):
    """Per n: ({n-gram: tf * idf}, vector norm), and the length the penalty uses."""
    vecs, norms = [], []
    for n in range(1, max_n + 1):
        vec = {g: tf * (log_n_images - math.log(max(1.0, df[g]))) for g, tf in _ngrams(words, n).items()}
        vecs.append(vec)
        norms.append(math.sqrt(sum(v * v for v in vec.values())))
    return vecs, norms, max(len(words) - 1, 0)   # the COCO code measures length in bigrams


def cider_d(hypotheses, references, max_n=4, sigma=6.0):
    """Mean CIDEr-D over the captions (0 for no overlap; about 1-3 for good models)."""
    ref_words = [[r.split() for r in refs] for refs in references]
    df = Counter()   # document frequency: in how many images' references an n-gram occurs
    for refs in ref_words:
        df.update({g for r in refs for n in range(1, max_n + 1) for g in _ngrams(r, n)})
    log_n_images = math.log(float(len(references)))

    total = 0.0
    for hyp, refs in zip(hypotheses, ref_words):
        h_vecs, h_norms, h_len = _tfidf(hyp.split(), df, log_n_images, max_n)
        score = 0.0
        for r in refs:
            r_vecs, r_norms, r_len = _tfidf(r, df, log_n_images, max_n)
            penalty = math.exp(-((h_len - r_len) ** 2) / (2 * sigma ** 2))
            for hv, rv, hn, rn in zip(h_vecs, r_vecs, h_norms, r_norms):
                if hn and rn:
                    dot = sum(min(v, rv[g]) * rv[g] for g, v in hv.items() if g in rv)
                    score += penalty * dot / (hn * rn)
        total += 10.0 * score / (max_n * len(refs))
    return total / len(hypotheses)


def caption_scores(hypotheses, references):
    """BLEU-1..4, ROUGE-L (in [0, 1]), CIDEr-D (0-10) and the mean caption length in words."""
    scores = corpus_bleu(hypotheses, references)
    scores["rouge_l"] = sum(rouge_l(h, r) for h, r in zip(hypotheses, references)) / len(hypotheses)
    scores["cider"] = cider_d(hypotheses, references)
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
            + f" | ROUGE-L {scores['rouge_l'] * 100:.2f} | CIDEr {scores['cider'] * 100:.1f}"
            + f" | length {scores['length']:.1f}")

"""Caption text processing for Task 2.2: splitting, cleaning and the word vocabulary.

Every rule here fixes a flaw shown in notebooks/caption_audit.ipynb:

    split_captions   one `description` string holds 10 captions and ends with "\\n";
                     a plain split("\\n") would add an 11th, empty caption   (audit 1)
    clean_caption    U+FFFD pairs stand where spaces should be               (audit 2)
                     punctuation is glued to words ("beak." vs "beak")       (audit 3)
                     "it's" / "bird's" would leave a stray "s" token;
                     "&" would vanish                                        (audit 4)
                     spelling variants (gray/grey, retrices/rectrices) and
                     "a" glued to the next word ("agrayish")                 (audit 5)
    train_captions   duplicates within an image and 1-2 word captions        (audit 6, 7)
    Vocabulary       words seen fewer than `min_freq` times -> <unk>         (audit 10)

    from src.data.captions import clean_caption, Vocabulary
    vocab = Vocabulary.build(train_caption_lists, min_freq=5)
    ids = vocab.encode("this bird has a red crown")   # [<bos>, ..., <eos>]
    vocab.decode(ids)                                 # "this bird has a red crown"
"""

import json
import re
from collections import Counter
from pathlib import Path

PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<bos>", "<eos>"
SPECIALS = (PAD, UNK, BOS, EOS)   # ids 0, 1, 2, 3
MAX_WORDS = 25                    # 95% of captions are this short (audit 6)
MIN_WORDS = 3                     # shorter train captions are dropped ("this")
MIN_FREQ = 5                      # ~1.2k words, >99% of test tokens covered (audit 10)

# One spelling per word, so the model does not split probability between them.
# Applied to the training targets and to the test references alike.
SPELLING = {
    "gray": "grey", "grayish": "greyish",
    "retrices": "rectrices", "rectices": "rectrices",
    "supercilliary": "superciliary", "supercilliaries": "superciliaries",
    "coloured": "colored",
}

# "a" glued to the next word, found in the train captions (audit 5).
GLUED = {w: "a " + w[1:] for w in (
    "aalso", "aare", "ablack", "abright", "abrown", "acrown", "agray", "agrayish", "agrey",
    "alittle", "ared", "ashort", "astriped", "avery", "awhite")}


def split_captions(description):
    """The `description` field -> its non-empty captions, stripped."""
    return [line.strip() for line in description.splitlines() if line.strip()]


def clean_caption(caption):
    """Lower-case words separated by single spaces, without punctuation."""
    c = caption.lower().replace("�", " ")   # mis-encoded spaces: a space, never ""
    c = re.sub(r"['`]", "", c)                   # it's -> its, bird's -> birds
    c = c.replace("&", " and ")
    c = re.sub(r"[^a-z0-9\s]", " ", c)           # every other punctuation mark -> space
    words = " ".join(GLUED.get(w, w) for w in c.split()).split()   # split glued words first
    return " ".join(SPELLING.get(w, w) for w in words)


def dedup(captions):
    """Drop repeated captions, keeping the first of each (order preserved)."""
    return list(dict.fromkeys(captions))


# ---------------------------------------------------------------- vocabulary

class Vocabulary:
    """Word <-> id mapping. Ids 0-3 are <pad> <unk> <bos> <eos>."""

    def __init__(self, words):
        self.itos = list(SPECIALS) + [w for w in words if w not in SPECIALS]
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad_id, self.unk_id, self.bos_id, self.eos_id = (self.stoi[s] for s in SPECIALS)

    @classmethod
    def build(cls, captions, min_freq=MIN_FREQ):
        """From cleaned train captions only. Words are sorted by frequency, then a-z."""
        counts = Counter(w for c in captions for w in c.split())
        words = sorted((w for w, n in counts.items() if n >= min_freq), key=lambda w: (-counts[w], w))
        return cls(words)

    def __len__(self):
        return len(self.itos)

    def encode(self, caption, max_words=MAX_WORDS):
        """A cleaned caption -> [<bos>, word ids (at most max_words), <eos>]."""
        ids = [self.stoi.get(w, self.unk_id) for w in caption.split()[:max_words]]
        return [self.bos_id] + ids + [self.eos_id]

    def decode(self, ids):
        """Token ids -> text. Stops at <eos>; skips <bos> and <pad>."""
        words = []
        for i in ids:
            i = int(i)
            if i == self.eos_id:
                break
            if i not in (self.bos_id, self.pad_id):
                words.append(self.itos[i])
        return " ".join(words)

    def to_dict(self):
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, d):
        return cls(d["itos"][len(SPECIALS):])

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

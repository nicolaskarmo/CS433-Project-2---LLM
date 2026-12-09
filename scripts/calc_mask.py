"""Zero the loss weight of in-text equation results in selected SFT sources.

The catalog text is unchanged; only which existing tokens are supervised changes. After a supervised
token ending in '=', optional whitespace/'$' tokens stay supervised and the following run of number
tokens (digits, '.', ',', leading '-') gets weight 0. Tool outputs are already unsupervised.
"""
from collections import Counter
import json
import re
from pathlib import Path

NUM = re.compile(r"^-?[\d.,]+$")
GAP = re.compile(r"^[\s$]*$")


class CalcMask:
    def __init__(self, tokenizer, sources):
        self.sources = set(sources)
        self.tokenizer = tokenizer
        self.text = {}
        self.masked = Counter()
        self.equations = Counter()
        self.conversations = Counter()

    def piece(self, token):
        if token not in self.text:
            self.text[token] = self.tokenizer.decode([token])
        return self.text[token]

    def __call__(self, ids, mask, source):
        if source not in self.sources:
            return mask
        out = list(mask)
        n = len(ids)
        i = 0
        hit = False
        while i < n:
            if mask[i] and self.piece(ids[i]).rstrip().endswith("=") and not self.piece(ids[i]).rstrip().endswith(("==", "<=", ">=", "!=")):
                j = i + 1
                while j < n and mask[j] and GAP.match(self.piece(ids[j])) and self.piece(ids[j]) != "":
                    j += 1
                k = j
                while k < n and mask[k] and NUM.match(self.piece(ids[k])):
                    out[k] = 0
                    k += 1
                if k > j:
                    self.masked[source] += k - j
                    self.equations[source] += 1
                    hit = True
                i = max(k, i + 1)
            else:
                i += 1
        self.conversations[source] += hit
        return out

    def write(self, path):
        Path(path).write_text(json.dumps({"sources": sorted(self.sources), "masked_tokens": self.masked,
                                          "masked_equations": self.equations,
                                          "conversations_with_mask": self.conversations}, sort_keys=True) + "\n")

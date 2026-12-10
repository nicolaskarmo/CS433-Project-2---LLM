"""Zero the loss weight of in-text equation results in selected SFT sources.

The catalog text is unchanged; only which existing tokens are supervised changes. After a supervised
token ending in '=', optional whitespace/'$' tokens stay supervised and the following run of number
tokens (digits, '.', ',', leading '-') gets weight 0. Tool outputs are already unsupervised.
"""
import re

NUM = re.compile(r"^-?[\d.,]+$")
GAP = re.compile(r"^[\s$]+$")
COMPARISONS = ("==", "<=", ">=", "!=")


class CalcMask:
    def __init__(self, tokenizer, sources):
        self.tokenizer = tokenizer
        self.sources = set(sources)
        self.text = {} # token id -> text

    def piece(self, token):
        if token not in self.text:
            self.text[token] = self.tokenizer.decode([token])
        return self.text[token]

    def __call__(self, ids, mask, source):
        """The supervision mask of one conversation of this source, without its in-text equation results."""
        if source not in self.sources:
            return mask
        out = list(mask)
        i = 0
        while i < len(ids):
            text = self.piece(ids[i]).rstrip()
            equation = mask[i] and text.endswith("=") and not text.endswith(COMPARISONS)
            i += 1
            if equation:
                while i < len(ids) and mask[i] and GAP.match(self.piece(ids[i])):
                    i += 1
                while i < len(ids) and mask[i] and NUM.match(self.piece(ids[i])):
                    out[i] = 0
                    i += 1
        return out

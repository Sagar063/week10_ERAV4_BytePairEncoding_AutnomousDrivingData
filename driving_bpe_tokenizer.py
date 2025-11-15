import re
from collections import Counter, defaultdict
import json

class DrivingBPETokenizer:
    def __init__(self, vocab=None, merges=None, special_tokens=None):
        self.vocab = vocab or {}
        self.merges = merges or []
        self.bpe_ranks = {tuple(pair): i for i, pair in enumerate(self.merges)}
        self.special_tokens = special_tokens or ["<pad>", "<unk>", "<bos>", "<eos>"]

        for tok in self.special_tokens:
            if tok not in self.vocab:
                self.vocab[tok] = len(self.vocab)

    # --------------------------------------
    # TRAINING
    # --------------------------------------
    @staticmethod
    def _get_stats(vocab):
        pairs = defaultdict(int)
        for word, freq in vocab.items():
            for i in range(len(word) - 1):
                pairs[(word[i], word[i+1])] += freq
        return pairs

    @staticmethod
    def _merge_vocab(pair, v_in):
        v_out = {}
        bigram = ' '.join(pair)
        new_symbol = '▁'.join(pair)
        pattern = re.compile(r'(?<!\S)' + re.escape(bigram) + r'(?!\S)')

        for word, freq in v_in.items():
            w = ' '.join(word)
            w_new = pattern.sub(new_symbol, w)
            v_out[tuple(w_new.split())] = freq
        return v_out

    def train(self, sentences, vocab_size=8000, min_freq=2):
        word_freq = Counter()
        for sent in sentences:
            tokens = sent.split()
            if tokens:
                word_freq[tuple(tokens)] += 1

        vocab = dict(word_freq)
        merges = []

        print(f"> Initial unique sequences = {len(vocab)}")

        for i in range(vocab_size):
            stats = self._get_stats(vocab)
            if not stats:
                break
            best = max(stats, key=stats.get)
            if stats[best] < min_freq:
                print("Stopping early — low frequency merges.")
                break

            vocab = self._merge_vocab(best, vocab)
            merges.append(best)

            if (i + 1) % 100 == 0:
                print(f"Merge {i+1}/{vocab_size}: {best} freq={stats[best]}")

        self.merges = merges
        self.bpe_ranks = {tuple(pair): i for i, pair in enumerate(merges)}

        # Collect all symbols that remain after BPE merges
        symbols = set()
        for w in vocab:
            symbols.update(w)

        print(f"> Total merges learned            = {len(merges)}")
        print(f"> #unique symbols after merging   = {len(symbols)}")

        # Rebuild vocab: special tokens first, then symbols
        self.vocab = {}
        for tok in self.special_tokens:
            if tok not in self.vocab:
                self.vocab[tok] = len(self.vocab)

        for s in sorted(symbols):
            if s not in self.vocab:
                self.vocab[s] = len(self.vocab)

        print(f"> Final vocab size (incl specials) = {len(self.vocab)}")


    # --------------------------------------
    # ENCODE
    # --------------------------------------
    @staticmethod
    def _get_pairs(word):
        pairs = set()
        prev = word[0]
        for t in word[1:]:
            pairs.add((prev, t))
            prev = t
        return pairs

    def encode_tokens(self, tokens):
        word = tuple(tokens)
        pairs = self._get_pairs(word)
        if not pairs:
            return list(word)

        while True:
            min_pair = None
            min_rank = float("inf")
            for p in pairs:
                r = self.bpe_ranks.get(p, float("inf"))
                if r < min_rank:
                    min_rank = r
                    min_pair = p

            if min_pair is None or min_pair not in self.bpe_ranks:
                break

            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(min_pair[0], i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                if j < len(word) - 1 and word[j+1] == min_pair[1]:
                    new_word.append('▁'.join(min_pair))
                    i = j + 2
                else:
                    new_word.append(word[j])
                    i = j + 1

            word = tuple(new_word)
            if len(word) == 1:
                break

            pairs = self._get_pairs(word)

        return list(word)

    # --------------------------------------
    # SAVE / LOAD
    # --------------------------------------
    def save(self, path):
        obj = {
            "vocab": self.vocab,
            "merges": self.merges,
            "special_tokens": self.special_tokens,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(vocab=data["vocab"], merges=data["merges"], special_tokens=data["special_tokens"])

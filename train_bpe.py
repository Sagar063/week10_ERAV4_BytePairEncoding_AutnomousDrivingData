from pathlib import Path
import sys

from driving_bpe_tokenizer import DrivingBPETokenizer
from prepare_dataset import load_and_prepare


# ---------------------------------
# TEE LOGGER: print to console + file
# ---------------------------------
class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
            except ValueError:
                # stream already closed
                pass

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except ValueError:
                # stream already closed
                pass



# Create log file and tee stdout
log_path = Path("bpe_training_log.txt")
log_file = log_path.open("w", encoding="utf-8")
sys.stdout = Tee(sys.stdout, log_file)


# ---------------------------------
# LOAD DATASET
# ---------------------------------
DATA_PATH = Path("data/us101.txt")

sentences = load_and_prepare(DATA_PATH)

# QUICK TEST: use only a subset to speed things up
QUICK_TEST = False

if QUICK_TEST:
    sentences = sentences[:1000]   # first 1000 sentences (or even 500)
    print(f"[QUICK TEST] Using only {len(sentences)} sentences for training")



# ---------------------------------
# TRAIN BPE
# ---------------------------------
tokenizer = DrivingBPETokenizer()

if QUICK_TEST:
    tokenizer.train(sentences, vocab_size=300, min_freq=3)  # smaller vocab for fast test
else:
    tokenizer.train(sentences, vocab_size=12000, min_freq=3)

tokenizer.save("driving_bpe.json")


# ---------------------------------
# COMPRESSION STATS
# ---------------------------------
def compute_bpe_stats(sentences, tokenizer, limit=None):
    """
    Computes:
      - Avg original tokens per sentence
      - Avg BPE tokens per sentence
      - Min/Max sentence lengths
      - Global compression ratio (avg_orig / avg_bpe)
    """
    if limit is None or limit > len(sentences):
        limit = len(sentences)

    total_atomic = 0
    total_bpe = 0

    min_atomic = float("inf")
    max_atomic = 0
    min_bpe = float("inf")
    max_bpe = 0

    for i, s in enumerate(sentences[:limit]):
        atomic_tokens = s.split()
        bpe_tokens = tokenizer.encode_tokens(atomic_tokens)

        la = len(atomic_tokens)
        lb = len(bpe_tokens)

        total_atomic += la
        total_bpe += lb

        if la < min_atomic:
            min_atomic = la
        if la > max_atomic:
            max_atomic = la
        if lb < min_bpe:
            min_bpe = lb
        if lb > max_bpe:
            max_bpe = lb

    avg_atomic = total_atomic / limit
    avg_bpe = total_bpe / limit
    cr = avg_atomic / avg_bpe

    print("\n====================== COMPRESSION REPORT ======================")
    print(f" Sentences evaluated:       {limit}")
    print(f" Avg original length:       {avg_atomic:.2f} tokens/sentence")
    print(f" Avg BPE length:            {avg_bpe:.2f} tokens/sentence")
    print(f" Min/Max original length:   {min_atomic} / {max_atomic}")
    print(f" Min/Max BPE length:        {min_bpe} / {max_bpe}")
    print(f" Global Compression Ratio:  {cr:.2f}x")
    print("===============================================================\n")

    return cr


cr = compute_bpe_stats(sentences, tokenizer)
print("Final Compression Ratio =", cr)
print("Final Vocab Size        =", len(tokenizer.vocab))

# optionally close log file explicitly (not mandatory, but clean)
log_file.close()

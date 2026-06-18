"""gzip as a language model: beam-search text generation by compression."""

from __future__ import annotations

import argparse
import heapq
import math
import random
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor

# DEFLATE's match window: context older than this is invisible to the matcher.
# Default just under it (leaving room for the recent-output tail), since a fuller
# window gives gzip more corpus to draw from and visibly less degenerate looping.
GZIP_WINDOW = 32768
DEFAULT_WINDOW = 30000
MAX_WINDOW_MATCH = 256
MIN_WINDOW_MATCH = 4


def corpus_alphabet(data: bytes) -> tuple[int, ...]:
    """Byte values that occur in ``data`` — the only ones worth generating.

    A byte absent from the corpus can never extend a match, so it could only ever
    be chosen on a tie; dropping the other ~180 values is a free speedup. Falls
    back to all 256 bytes for empty input.
    """
    return tuple(sorted(set(data))) or tuple(range(256))


def select_corpus_window(
    corpus: bytes,
    recent: bytes,
    window: int,
    *,
    lookahead: int = 64,
) -> bytes:
    """Return the corpus bytes that should be visible to gzip.

    DEFLATE can only match against its recent 32 KiB history. For large corpora,
    using the first ``window`` bytes leaves most examples invisible. Instead,
    find the longest suffix of the current context that appears in the corpus and
    expose that occurrence plus some following bytes, so candidate continuations
    can match what came next in the corpus.
    """
    if not corpus or window <= 0:
        return b""

    budget = min(window, max(0, GZIP_WINDOW - len(recent)))
    if budget <= 0:
        return b""

    max_match = min(len(recent), MAX_WINDOW_MATCH)
    for suffix_len in range(max_match, MIN_WINDOW_MATCH - 1, -1):
        needle = recent[-suffix_len:]
        hit = corpus.rfind(needle)
        if hit < 0:
            continue

        follow = min(max(lookahead, 64), max(0, budget // 2))
        end = min(len(corpus), hit + suffix_len + follow)
        start = max(0, end - budget)
        return corpus[start:end]

    return corpus[:budget]


def build_successors(window: bytes, k: int) -> dict[bytes, tuple[int, ...]]:
    """Map every k-byte gram in ``window`` to the sorted bytes that follow it."""
    succ: dict[bytes, set[int]] = {}
    for i in range(len(window) - k):
        succ.setdefault(window[i:i + k], set()).add(window[i + k])
    return {gram: tuple(sorted(s)) for gram, s in succ.items()}


def step_alphabet(
    context_tail: bytes,
    successors: dict[bytes, tuple[int, ...]] | None,
    k: int,
    full: tuple[int, ...],
    full_set: frozenset[int],
    min_size: int,
) -> tuple[int, ...]:
    """Candidate bytes after ``context_tail``, optionally pruned by successors."""
    if successors is None or len(context_tail) < k:
        return full

    pruned = successors.get(context_tail[-k:])
    if pruned is None:
        return full

    if pruned != full:
        pruned = tuple(b for b in pruned if b in full_set)
        if not pruned:
            return full

    if len(pruned) < min_size:
        return full
    return pruned


def candidate_lengths(
    context: bytes,
    sequences: list[bytes],
    *,
    level: int = 9,
    pool: ThreadPoolExecutor | None = None,
) -> list[int]:
    """Compressed length of ``context + seq`` for each seq, sharing the context.

    Compresses ``context`` once into a ``compressobj``, then clones its encoder
    state per candidate and feeds only that candidate. Identical to
    ``len(zlib.compress(context + seq, level))`` for each seq, but the expensive
    match search over ``context`` happens a single time.
    """
    base = zlib.compressobj(level)
    head = len(base.compress(context))

    def length_for(seq: bytes) -> int:
        clone = base.copy()
        return head + len(clone.compress(seq) + clone.flush(zlib.Z_FINISH))

    if pool is not None:
        return list(pool.map(length_for, sequences))
    return [length_for(seq) for seq in sequences]


def generate(
    corpus: bytes,
    prompt: bytes,
    length: int,
    *,
    window: int = DEFAULT_WINDOW,
    horizon: int = 24,
    beam_width: int = 32,
    temperature: float = 0.5,
    tail: int = 80,
    level: int = 9,
    workers: int = 1,
    alphabet: tuple[int, ...] | None = None,
    seed: int | None = None,
    prune_k: int = 4,
    prune_min: int = 0,
) -> bytes:
    """Generate ``length`` bytes continuing ``prompt``, primed by ``corpus``.

    Each step beam-searches ``horizon`` bytes deep and commits that span, then
    re-plans. Candidates are scored purely by compressed length. ``temperature
    == 0`` commits the most-compressible span; a positive temperature samples the
    final beams. Only the last ``tail`` bytes of output stay in the scoring
    context, so gzip cannot directly copy its own older history.
    """
    rng = random.Random(seed)
    if alphabet is None:
        alphabet = corpus_alphabet(corpus + prompt)
    alphabet_set = frozenset(alphabet)
    pool = ThreadPoolExecutor(workers) if workers > 1 else None

    # The selected window changes as the context moves. Consecutive spans often
    # reuse it, but older windows are unlikely to recur, so keep only one index.
    cached_window: bytes | None = None
    cached_successors: dict[bytes, tuple[int, ...]] | None = None

    out = bytearray()
    try:
        while len(out) < length:
            # gzip sees the corpus window plus only the recent tail of output.
            recent = (bytes(prompt) + bytes(out))[-tail:]
            corpus_window = select_corpus_window(
                corpus, recent, window, lookahead=horizon
            )
            ctx = corpus_window + recent
            successors = None
            if prune_k > 0:
                if corpus_window != cached_window:
                    cached_window = corpus_window
                    cached_successors = build_successors(corpus_window, prune_k)
                successors = cached_successors

            beams: list[bytes] = [b""]
            beam_lens: list[int] = [0]
            for _ in range(horizon):
                cand = [
                    h + bytes([b])
                    for h in beams
                    for b in step_alphabet(
                        recent + h,
                        successors,
                        prune_k,
                        alphabet,
                        alphabet_set,
                        prune_min,
                    )
                ]
                lens = candidate_lengths(ctx, cand, level=level, pool=pool)
                order = heapq.nsmallest(
                    beam_width, range(len(cand)), key=lens.__getitem__
                )
                beams = [cand[i] for i in order]
                beam_lens = [lens[i] for i in order]

            # beams are sorted ascending by length: beams[0] is most compressible.
            if temperature <= 0:
                span = beams[0]
            else:
                best = beam_lens[0]
                weights = [math.exp(-(L - best) / temperature) for L in beam_lens]
                span = rng.choices(beams, weights=weights, k=1)[0]
            out += span
    finally:
        if pool is not None:
            pool.shutdown(wait=False)

    return bytes(out[:length])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="gzipt",
        description="Generate text using gzip as the language model: beam search "
                    "over a corpus that primes the compressor's window.",
    )
    p.add_argument("--corpus", "--prime", dest="corpus", metavar="FILE",
                   help="text file that primes gzip's window — the model's only "
                        "knowledge (generation copies/recombines from it)")
    p.add_argument("--prompt", default="", help="seed text to continue")
    p.add_argument("--length", type=int, default=200, help="bytes to generate (default 200)")

    # Beam-search knobs.
    p.add_argument("--horizon", type=int, default=24,
                   help="bytes looked ahead and committed per beam search")
    p.add_argument("--beam-width", type=int, default=32,
                   help="partial continuations kept each step (default 32)")
    p.add_argument("--temperature", type=float, default=0.5,
                   help="0 = most-compressible span; >0 samples the final beams "
                        "(default 0.5)")
    p.add_argument("--tail", type=int, default=80,
                   help="generated bytes kept in the scoring context; older output "
                        "is hidden to stop gzip copying itself (default 80)")

    # Compression / performance knobs.
    p.add_argument("--window", type=int, default=DEFAULT_WINDOW,
                   help=f"corpus bytes shown to gzip, <=32768 (default {DEFAULT_WINDOW})")
    p.add_argument("--level", type=int, default=9, help="gzip level 0-9 (default 9)")
    p.add_argument("--workers", type=int, default=8,
                   help="threads for candidate scoring; zlib releases the GIL (default 8)")
    p.add_argument("--seed", type=int, default=3, help="RNG seed (for --temperature > 0)")
    p.add_argument("--prune-k", type=int, default=4,
                   help="restrict each step's candidate bytes to successors of "
                        "the trailing k-gram in the selected corpus window; 0 "
                        "disables pruning (default 4)")
    p.add_argument("--prune-min", type=int, default=0,
                   help="fall back to the full alphabet when a pruned set is "
                        "smaller than this; 0 always trusts non-empty successor "
                        "sets (default 0)")

    args = p.parse_args(argv)

    corpus = b""
    if args.corpus:
        with open(args.corpus, "rb") as fh:
            corpus = fh.read()
    prompt = args.prompt.encode("utf-8", errors="replace")

    out = generate(
        corpus, prompt, args.length,
        window=args.window, horizon=args.horizon, beam_width=args.beam_width,
        temperature=args.temperature, tail=args.tail, level=args.level,
        workers=args.workers, seed=args.seed,
        prune_k=args.prune_k, prune_min=args.prune_min,
    )

    text = (prompt + out).decode("utf-8", errors="replace")
    sys.stdout.write(text if text.endswith("\n") else text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

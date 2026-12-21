# BPE
import os
import regex as re
from collections import Counter

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

pat = re.compile(PAT)

def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[
    dict[int, bytes],
    list[tuple[bytes, bytes]]
]:
    vocab: dict[int, bytes] = {}
    merges: list[tuple[bytes, bytes]] = []

    return vocab, merges

def _init_vocab(
    special_tokens: list[str],
) -> dict[int, bytes]:
    vocab = {
        i: bytes([i])
        for i in range(256)
    }
    next_id = 256

    for i, token in enumerate(special_tokens):
        if token not in vocab:
            vocab[next_id] = bytes(token, "utf-8")
            next_id += 1
    return vocab

def _count_pre_tokens(
    input_path: str | os.PathLike,
    special_tokens: list[str],
) -> dict[tuple[bytes, ...], int]:
    pre_token_freqs = Counter()

    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()
        special_tokens = sorted(special_tokens, key=lambda x: len(x), reverse=True)

        special_token_pat = r"|".join(
                re.escape(special_token)
                for special_token in special_tokens
            )
        special_token_pat = "(" + special_token_pat + ")"
        special_token_pat = re.compile(special_token_pat)
        parts = special_token_pat.split(text)
        for part in parts:
            if part not in special_tokens:


    return dict(pre_token_freqs)


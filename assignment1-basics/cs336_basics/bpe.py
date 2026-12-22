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
    vocab: dict[int, bytes] = _init_vocab(special_tokens)
    merges: list[tuple[bytes, bytes]] = []

    if vocab_size < len(vocab):
        raise ValueError("vocab_size is too small")

    word_freqs = _count_pre_tokens(input_path, special_tokens)

    while len(vocab) < vocab_size:
        pair_freqs = _count_pair_freqs(word_freqs)
        best_pair = _find_best_pair(pair_freqs)

        if best_pair is None:
            break

        word_freqs = _merge_word_freqs(word_freqs, best_pair)
        vocab[len(vocab)] = b"".join(best_pair)
        merges.append(best_pair)

    return vocab, merges

def _init_vocab(
    special_tokens: list[str],
) -> dict[int, bytes]:
    vocab = {
        i: bytes([i])
        for i in range(256)
    }
    next_id = 256

    if "" in special_tokens:
        raise ValueError("special_tokens cannot contain empty")
    
    for token in special_tokens:
        token_bytes = token.encode("utf-8")
        if token_bytes not in vocab.values():
            vocab[next_id] = token_bytes
            next_id += 1
    return vocab

def _count_pre_tokens(
    input_path: str | os.PathLike,
    special_tokens: list[str],
) -> dict[tuple[bytes, ...], int]:
    pre_token_freqs = Counter()

    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()
        if special_tokens:
            special_tokens = sorted(special_tokens,
                                    key=lambda x: len(x),
                                    reverse=True,
                                    )

            special_token_pat = r"|".join(
                re.escape(special_token)
                for special_token in special_tokens
            )
            special_token_pat = re.compile(special_token_pat)
            parts = special_token_pat.split(text)
        else:
            parts = [text]

        for part in parts:
            for match in pat.finditer(part):
                pre_token = match.group()
                byte_tokens = tuple(
                    bytes([byte])
                    for byte in pre_token.encode("utf-8")
                )
                pre_token_freqs[byte_tokens] += 1

    return pre_token_freqs

def _count_pair_freqs(
    word_freqs: dict[tuple[bytes, ...], int],
) -> dict[tuple[bytes, bytes], int]:
    pair_freqs = Counter()

    for word, freq in word_freqs.items():
        # 下面两种实现方式都可以
        #for i in range(len(word) - 1):
         #   pair = (word[i], word[i + 1])
          #  pair_freqs[pair] += freq
        for pair in zip(word, word[1:]):
            pair_freqs[pair] += freq

    return pair_freqs

def _find_best_pair(
    pair_freqs: dict[tuple[bytes, bytes], int],
) -> tuple[bytes, bytes] | None :
    best_pair = None
    best_freq = -1

    for pair, freq in pair_freqs.items():
        if (
            best_pair is None
            or freq > best_freq
            or (freq == best_freq and pair > best_pair)  
        ):
            best_pair = pair
            best_freq = freq

    return best_pair

def _merge_word_freqs(
    word_freqs: dict[tuple[bytes, ...], int],
    pair: tuple[bytes, bytes],
) -> dict[tuple[bytes, ...], int]:
    new_word_freqs = Counter()

    for word, freq in word_freqs.items():
        if pair[0] in word:
            new_word = _merge_tokens(word, pair)
            new_word_freqs[new_word] += freq
        else:
            new_word_freqs[word] += freq

    return new_word_freqs

def _merge_tokens(
    tokens: tuple[bytes, ...],
    pair: tuple[bytes, bytes],
) -> tuple[bytes, ...]:
    new_tokens: list[bytes] = []
    i = 0

    while i < len(tokens):
        if tokens[i] == pair[0] and i < len(tokens) - 1 and tokens[i + 1] == pair[1]:
            new_tokens.append(b"".join(pair))
            i += 2
        else:
            new_tokens.append(tokens[i])
            i += 1
    
    return tuple(new_tokens)


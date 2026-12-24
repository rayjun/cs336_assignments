# bpe new version2 add queue and priority Queue + Multiprocessing
import os
import regex as re
from collections import Counter, defaultdict
from dataclasses import dataclass
import heapq
from typing import BinaryIO
from multiprocessing import Pool

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
pat = re.compile(PAT)

@dataclass(frozen=True)
class PairCandidate:
    freq: int
    pair: tuple[bytes, bytes]

    def __lt__(self, other: "PairCandidate") -> bool:
        return (self.freq, self.pair) > (
            other.freq, other.pair
        )

def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    num_workers: int = 1,
) -> tuple[
    dict[int, bytes],
    list[tuple[bytes, bytes]]
]:
    vocab: dict[int, bytes] = _init_vocab(special_tokens)
    merges: list[tuple[bytes, bytes]] = []

    if vocab_size < len(vocab):
        raise ValueError("vocab_size is too small")

    word_freqs = _count_pre_tokens(
        input_path,
        special_tokens,
        num_workers,
        )

    words = list(word_freqs.keys())
    frequencies = list(word_freqs.values())

    del word_freqs

    pair_freqs, pair_to_words =  _build_pair_index(words, frequencies)

    heap = _build_pair_heap(pair_freqs)
    while len(vocab) < vocab_size:
        best_pair = _pop_best_pair(heap, pair_freqs)

        if best_pair is None:
            break

        changed_pairs = _merge_incremental(
            words,
            frequencies,
            pair_freqs,
            pair_to_words,
            best_pair,
            )

        for pair in changed_pairs:
            freq = pair_freqs.get(pair, 0)
            if freq > 0:
                heapq.heappush(heap, PairCandidate(freq, pair))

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
    num_workers: int = 1,
) -> dict[tuple[bytes, ...], int]:
    if num_workers < 1:
        raise ValueError("num_workers must be >= 1")

    if (
        num_workers == 1
        or set(special_tokens) != {"<|endoftext|>"}
    ):
        with open(input_path, "r", encoding="utf-8") as f:
            text = f.read()
            return _count_text(text, special_tokens)

    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(
            f,
            num_workers * 4,
            b"<|endoftext|>",
        )
    tasks = [
        (input_path, start, end, special_tokens)
        for start, end in zip(boundaries, boundaries[1:])
    ]

    if not tasks:
        return Counter()

    if len(tasks) == 1:
        return _count_chunk(tasks[0])

    pre_token_freqs = Counter()
    with Pool (
        processes=min(num_workers, len(tasks))
    ) as pool:
        for result in pool.imap_unordered(
            _count_chunk,
            tasks,
            chunksize=1
        ):
            pre_token_freqs.update(result)

    return pre_token_freqs

def _count_chunk(
    args: tuple[
        str | os.PathLike,
        int,
        int,
        list[str]],
) -> Counter[tuple[bytes, ...]]:
    input_path, start, end, special_tokens = args

    with open(input_path, "rb") as f:
        f.seek(start)
        chunk_bytes = f.read(end - start)
    text = chunk_bytes.decode("utf-8")
    # 保持与原来文本模式读取的换行行为一致
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    return _count_text(text, special_tokens)

def _count_text(
    text: str,
    special_tokens: list[str],
) -> Counter[tuple[bytes, ...]]:
    pre_token_freqs = Counter()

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

def _build_pair_index(
    words: list[tuple[bytes, ...]],
    frequencies: list[int],
) -> tuple[
    dict[tuple[bytes, bytes], int],
    dict[tuple[bytes, bytes], set[int]],
]:
    pair_freqs = Counter()
    pair_to_words = defaultdict(set)

    for word_id, word in enumerate(words):
        freq = frequencies[word_id]

        for pair in zip(word, word[1:]):
            pair_freqs[pair] += freq
            pair_to_words[pair].add(word_id)
    return pair_freqs, pair_to_words

def _merge_incremental(
    words: list[tuple[bytes, ...]],
    frequencies: list[int],
    pair_freqs: dict[tuple[bytes, bytes], int],
    pair_to_words: dict[tuple[bytes, bytes], set[int]],
    best_pair: tuple[bytes, bytes],
) -> set[tuple[bytes, bytes]]:
    changed_pairs: set[tuple[bytes, bytes]] = set()
    # 获取所有受影响的 word_id
    affected_word_ids = pair_to_words[best_pair].copy()
    for word_id in affected_word_ids:
        affected_word = words[word_id]
        freq = frequencies[word_id]
        # 统计旧的 pair
        old_pairs = Counter(zip(affected_word, affected_word[1:]))
        changed_pairs.update(old_pairs.keys())

        for pair, count in old_pairs.items():
            pair_freqs[pair] -= count * freq
            pair_to_words[pair].remove(word_id)

            if pair_freqs[pair] == 0:
                del pair_freqs[pair]
                del pair_to_words[pair]
        # 执行 merge
        new_word = _merge_tokens(affected_word, best_pair)

        # 增加新 pair 的统计信息
        new_pairs = Counter(zip(new_word, new_word[1:]))
        changed_pairs.update(new_pairs.keys())

        for pair, count in new_pairs.items():
            pair_freqs[pair] = (
                pair_freqs.get(pair, 0) + count * freq
            )
            pair_to_words.setdefault(pair, set()).add(word_id)

        words[word_id] = new_word
    return changed_pairs

def _build_pair_heap(
    pair_freqs: dict[tuple[bytes, bytes], int],
) -> list[PairCandidate]:
    heap = [
        PairCandidate(freq, pair)
        for pair, freq in pair_freqs.items()
    ]
    heapq.heapify(heap)
    return heap

def _pop_best_pair(
    heap: list[PairCandidate],
    pair_freqs: dict[tuple[bytes, bytes], int],
) -> tuple[bytes, bytes] | None:
    while heap:
        candidate = heapq.heappop(heap)
        current_freq = pair_freqs.get(candidate.pair, 0)
        if current_freq > 0 and current_freq == candidate.freq:
            return candidate.pair
    return None

# 来自 CS336 官方质量，正确切割语料边界
def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))

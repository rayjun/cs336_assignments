from collections.abc import Iterable, Iterator

import regex as re


class Tokenizer:
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    # 初始化
    def __init__(self,
                 vocab: dict[int, bytes],
                 merges: list[tuple[bytes, bytes]],
                 special_tokens: list[str] | None = None) -> None:

        # 初始化分词逻辑
        self.pat = re.compile(self.PAT)

        self.vocab: dict[int, bytes] = vocab.copy()
        self.merges: list[tuple[bytes,bytes]] = merges.copy()
        self.special_tokens: list[str] = (
                special_tokens.copy()
                if special_tokens is not None
                else []
                )
        self.reverse_vocab: dict[bytes, int] = {}
        for tokenId, s in self.vocab.items():
            self.reverse_vocab[s] = tokenId

        self.merge_ranks: dict[tuple[bytes, bytes], int] = {}
        for index, m in enumerate(self.merges):
            self.merge_ranks[m] = index

    # 预分词实现
    def _pre_tokenize(self, text: str) -> list[str]:
        return self.pat.findall(text)

    @classmethod
    def from_list(
            cls,
            vocab_filepath: str,
            merges_filepath: str,
            special_tokens: list[str] | None = None,
            ) -> "Tokenizer":
        raise NotImplementedError

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        token_id = self.reverse_vocab[text.encode("utf-8")]

        if token_id:
            return [token_id]

        return []


    def decode(self, ids: list[int]) -> str:
        if not ids:
            return ""
        result = ""
        for id in ids:
            if str := self.vocab[id]:
                result += str.decode("utf-8")

        return result

    def encode_iterable(
            self,
            iterable: Iterable[str],
            ) -> Iterable[int]:
        raise NotImplementedError

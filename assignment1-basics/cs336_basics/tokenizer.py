from collections.abc import Iterable, Iterator


class Tokenizer:

    # 初始化
    def __init__(self,
                 vocab: dict[int, bytes],
                 merges: list[tuple[bytes, bytes]],
                 special_tokens: list[str] | None = None) -> None:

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

    @classmethod
    def from_list(
            cls,
            vocab_filepath: str,
            merges_filepath: str,
            special_tokens: list[str] | None = None,
            ) -> "Tokenizer":
        raise NotImplementedError

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def encode_iterable(
            self,
            iterable: Iterable[str],
            ) -> Iterable[int]:
        raise NotImplementedError

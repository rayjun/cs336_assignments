# Tokenizer.py
import regex as re
import json
from collections.abc import Iterable, Iterator

class Tokenizer:
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None
        ):
        # 初始化分词逻辑
        self.pat = re.compile(self.PAT)

        # 初始化词表
        self.vocab: dict[int, bytes] = vocab.copy()
        self.reverse_vocab: dict[bytes, int] = {}
        self.merges: list[tuple[bytes,bytes]] = merges.copy()
        self.merge_ranks: dict[tuple[bytes, bytes]] = {}
        self.special_tokens: list[str] = (
            special_tokens.copy()
            if special_tokens is not None
            else []
        )
        if "" in self.special_tokens:
            raise ValueError("Special token cannot be empty.")
        for token_id, token_bytes in self.vocab.items():
            self.reverse_vocab[token_bytes] = token_id

        self._register_special_tokens()
        self._build_special_tokens()

        self.max_special_length = max(
            map(len, self.special_tokens),
            default=0,
        )

        for rank, merge in enumerate(self.merges):
            self.merge_ranks[merge] = rank

    # 注册特殊符号
    def _register_special_tokens(self):
        next_id = max(self.vocab, default=-1) + 1

        for special_token in self.special_tokens:
            token_bytes = special_token.encode("utf-8")
            if token_bytes not in self.reverse_vocab:
                self.vocab[next_id] = token_bytes
                self.reverse_vocab[token_bytes] = next_id
                next_id += 1

    # 识别特殊符号
    def _build_special_tokens(self):
        if not self.special_tokens:
            self.special_token_pat = None
            return

        sorted_special_token = sorted(self.special_tokens, key=len, reverse=True)
        special_token_pat = r"|".join(
                re.escape(special_token)
                for special_token in sorted_special_token
            )
        special_token_pat = "(" + special_token_pat + ")"
        self.special_token_pat = re.compile(special_token_pat)

    def _split_special_tokens(self, text: str) -> list[str]:
        if not self.special_tokens:
            return [text]
        return self.special_token_pat.split(text)


    # 预分词实现
    def _pre_tokenize(self, text: str) -> list[str]:
        return self.pat.findall(text)

    # BEP merge 的具体实现
    def _apply_bpe(self, tokens: list[bytes]) -> list[bytes]:
        while len(tokens) > 1:
            best_pair = self._find_best_pair(tokens)
            if best_pair is None:
              break
            tokens = self._merge_pair(tokens, best_pair)

        return tokens

    def _find_best_pair(
        self,
        tokens: list[bytes],
    ) -> tuple[bytes, bytes] | None:
        best_pair: tuple[bytes, bytes] | None = None
        best_rank: float = float("inf")

        # 实现方式1，通过 for 循环实现
        #for i in range(len(tokens) - 1):
        #  pairs.append((tokens[i], tokens[i+1]))

        # 实现方式2，通过 zip 实现
        for pair in zip(tokens, tokens[1:]):
            if pair in self.merge_ranks:
                if self.merge_ranks[pair] < best_rank:
                   best_rank = self.merge_ranks[pair]
                   best_pair = pair

        return best_pair

    def _merge_pair(
        self,
        tokens: list[bytes],
        pair: tuple[bytes, bytes],
    ) -> list[bytes]:
        new_tokens: list[bytes] = []
        i = 0

        while i < len(tokens):
          if i + 1 < len(tokens) and tokens[i] == pair[0] and tokens[i+1] == pair[1]:
            new_tokens.append(pair[0] + pair[1])
            i += 2
          else:
            new_tokens.append(tokens[i])
            i += 1
        return new_tokens

    def decode(self, ids: list[int]) -> str:
        parts: list[bytes] = []
        for token_id in ids:
          if token_id in self.vocab:
            parts.append(self.vocab[token_id])
          else:
            raise KeyError(f"Unknown token: {token_id}")
        return b"".join(parts).decode("utf-8", errors="replace")

    # 对于常规文本的处理
    def _encode_ordinary(self, text: str) -> list[int]:
        ids: list[int] = []
        for pre_token in self._pre_tokenize(text):
            ids.extend(self._encode_pre_token(pre_token))
        return ids

    def _encode_pre_token(self, pre_token: str) -> list[int]:
        ids: list[int] = []
        token_bytes = pre_token.encode("utf-8")
        byte_tokens = [bytes([byte]) for byte in token_bytes]
        bpe_tokens = self._apply_bpe(byte_tokens)

        for token in bpe_tokens:
            if token in self.reverse_vocab:
                ids.append(self.reverse_vocab[token])
            else:
                raise KeyError(f"Unknown token: {token}")
        return ids



    # 可以兼容 special token 的 encode 实现
    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        parts = self._split_special_tokens(text)
        for part in parts:
            if part in self.special_tokens:
                ids.append(self.reverse_vocab[part.encode("utf-8")])
            else:
                 ids.extend(self._encode_ordinary(part))
        return ids

    # 跨 Chunk 边界的 Streaming BPE Tokenizer
    ## 不需要等待所有文档读取完成，而是在读取文本的过程中，不断确定哪些内容可以胖圈编码，然后逐个
    ## 输出 Token ID
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        # 初始化与读取数据
        ## 保存的是已经读取，但是还没有完成编码的原始文本
        buffer: str =  ""
        ## 判断是否配置了 Special Tokens，如果没有，就跳过 Stage1
        check_special_token = bool(self.special_tokens)
        for text in iterable:
            ## 读取新的 Chunk，将它追加到之前尚未处理的文本后面
            buffer += text

            # Stage1: 处理存在 Special Token 的情况
            while check_special_token:
                ## 循环查找 Special Token
                match = self.special_token_pat.search(buffer)
                if match is None:
                    break

                ## 如果目前还不能确定特殊字符长度，那么继续等下一个字符，直到确定不可能超过
                ## Special Token 的最大长度，处理重叠 Special Tokens 的逻辑
                if len(buffer) - match.start() < self.max_special_length:
                    break
                ## 根据 Special Token 划分 buffer
                ## before 已经可以完整编码的文本
                ## after 可能还没有读取完成，需要继续保留
                before = buffer[:match.start()]
                after = buffer[match.end():]
                ## 按照顺序输出 Token ID
                yield from self._encode_ordinary(before)
                ## 直接将 Special Token 转换为一个 Token ID，不再执行 BPE Merge
                yield self.reverse_vocab[match.group().encode("utf-8")]
                ## 更新 Buffer
                buffer = after

            # Stage2: 处理普通文本
            ## 经过 Stage1 之后，当前 Buffer 中已经没有能够安全确定的 Special Token
            ## 但可能还存在:
            ## 完整的普通文本
            ## 尚未读取完整的 Pre-token
            ## 尚未读取完整的 Special Token
            ## 不能确定最终匹配长度的 Special Token

            ## 保护潜在的 Special Token
            guard_length = max(self.max_special_length - 1, 0)
            ## safe_end 只是排除了可能出现 Special Token 的区域，它还不是最终可以安全编码的边界。
            safe_end = max(0, len(buffer) - guard_length)
            ## 对候选文本执行预分词
            matches = list(
                self.pat.finditer(buffer[:safe_end])
            )

            ## 保留最后两个 Pre token
            stable_matches = matches[:-2]
            consumed = 0
            ## 然后对预匹配上了的分词进行 encode
            for match in stable_matches:
                yield from self._encode_pre_token(match.group())
                consumed = match.end()
            ## 更新 Buffer
            buffer = buffer[consumed:]

        # Stage3: 处理 EOF，当外层 for 循环结束时，意味着没有更多文本，直接对剩余文本编码
        if buffer:
            yield from self.encode(buffer)

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None,
    ) -> "Tokenizer":
        vocab: dict[int, bytes] = {}
        merges: list[tuple[bytes, bytes]] = []

        with open(vocab_filepath, "r", encoding="utf-8") as f:
            raw_vocab = json.load(f)
            for token, token_id in raw_vocab.items():
                vocab[int(token_id)] = bytes.fromhex(token)
        with open(merges_filepath, "r", encoding="utf-8") as f:
            for line in f:
                l = line.strip()
                if not l:
                    continue
                left, right = l.split()
                merges.append((
                    bytes.fromhex(left),
                    bytes.fromhex(right),
                ))

        return cls(
            vocab=vocab,
            merges=merges,
            special_tokens=special_tokens,
            )

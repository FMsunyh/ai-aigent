import re
from typing import List


class Tokenizer:
    """
    简单英文 Tokenizer。

    示例：
    "Python is a Programming Language!"
    ->
    ["python", "is", "a", "programming", "language"]
    """

    def tokenize(self, text: str) -> List[str]:

        if not isinstance(text, str):
            raise TypeError("text must be a string")

        text = text.lower()

        tokens = re.findall(r"[a-z0-9]+", text)

        return tokens

"""A small, local character-level language model trained from plain text."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Self



Context = tuple[str | None, ...]
Token = str | None


class TextModel:
    """A trainable n-gram text model with no third-party dependencies."""

    def __init__(self, order: int = 4) -> None:
        if order < 1:
            raise ValueError("order must be at least 1")
        self.order = order
        self._transitions: dict[Context, Counter[Token]] = defaultdict(Counter)

    def train(self, text: str) -> None:
        """Learn character transitions from text, treating each line as a sequence."""
        if not text.strip():
            raise ValueError("training text must not be empty")

        for line in text.splitlines():
            if not line:
                continue
            context: Context = (None,) * (self.order - 1)
            for token in (*line, None):
                for size in range(self.order):
                    suffix = context[-size:] if size else ()
                    self._transitions[suffix][token] += 1
                if token is not None and self.order > 1:
                    context = (context + (token,))[-(self.order - 1) :]

    def generate(
        self,
        prompt: str = "",
        max_chars: int = 200,
        seed: int | None = None,
    ) -> str:
        """Generate text from a prompt using learned transitions."""
        if max_chars < 0:
            raise ValueError("max_chars must not be negative")

        context_size = self.order - 1
        tail = tuple(prompt[-context_size:]) if context_size else ()
        context: Context = (None,) * (context_size - len(tail)) + tail
        rng = random.Random(seed)
        output = list(prompt)

        for _ in range(max_chars):
            transitions = self._transitions.get(context)
            if not transitions:
                break
            tokens, counts = zip(*transitions.items())
            token = rng.choices(tokens, weights=counts, k=1)[0]
            if token is None:
                break
            output.append(token)
            if context_size:
                context = (context + (token,))[-context_size:]

        return "".join(output)

    def save(self, path: str | Path) -> None:
        """Save the trained model as a JSON file."""
        data = {
            "order": self.order,
            "transitions": [
                {
                    "context": list(context),
                    "next": [[token, count] for token, count in counts.items()],
                }
                for context, counts in self._transitions.items()
            ],
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Load a model saved with :meth:`save`."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(order=data["order"])
        for entry in data["transitions"]:
            context = tuple(entry["context"])
            model._transitions[context].update(
                {token: count for token, count in entry["next"]}
            )
        return model


def main() -> int:
    parser = argparse.ArgumentParser(description="Train or run a local text model.")
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="train on a UTF-8 text file")
    train_parser.add_argument("corpus", type=Path)
    train_parser.add_argument("--output", type=Path, default=Path("my-model.json"))
    train_parser.add_argument("--order", type=int, default=4)

    generate_parser = commands.add_parser("generate", help="generate from a saved model")
    generate_parser.add_argument("model", type=Path)
    generate_parser.add_argument("--prompt", default="")
    generate_parser.add_argument("--max-chars", type=int, default=200)
    generate_parser.add_argument("--seed", type=int)

    args = parser.parse_args()
    if args.command == "train":
        model = TextModel(order=args.order)
        model.train(args.corpus.read_text(encoding="utf-8"))
        model.save(args.output)
        print(f"Trained model saved to {args.output}")
        return 0

    model = TextModel.load(args.model)
    print(
        model.generate(
            prompt=args.prompt,
            max_chars=args.max_chars,
            seed=args.seed,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

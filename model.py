"""A small, local character-level language model trained from plain text."""

from __future__ import annotations

import argparse
import torch as trainer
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


class NextValueModel(nn.Module):
    """A small neural network that predicts the next value in a sequence."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, values: Tensor) -> Tensor:
        return self.linear(values)


def train_next_value_model(
    values: Sequence[float] | np.ndarray | None = None,
    epochs: int = 1000,
    learning_rate: float = 0.01,
) -> tuple[NextValueModel, float]:
    """Train on adjacent numeric pairs, such as 1 -> 2 and 2 -> 3."""
    values = X if values is None else values
    if len(values) < 2:
        raise ValueError("training data must contain at least two numbers")
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if learning_rate <= 0 or not math.isfinite(learning_rate):
        raise ValueError("learning_rate must be a positive finite number")
    numeric_values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(numeric_values).all():
        raise ValueError("training data must contain only finite numbers")

    inputs = trainer.tensor(numeric_values[:-1]).reshape(-1, 1)
    targets = trainer.tensor(numeric_values[1:]).reshape(-1, 1)
    model = NextValueModel()
    optimizer = trainer.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        predictions = model(inputs)
        loss = loss_function(predictions, targets)
        loss.backward()
        optimizer.step()

    return model, float(loss.item())


def save_next_value_model(model: NextValueModel, path: str | Path) -> None:
    trainer.save(model.state_dict(), path)


def load_next_value_model(path: str | Path) -> NextValueModel:
    model = NextValueModel()
    state = trainer.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def predict_next_value(model: NextValueModel, value: float) -> float:
    model.eval()
    with trainer.no_grad():
        prediction = model(trainer.tensor([[value]], dtype=trainer.float32))
    return float(prediction.item())


class NumberTextModel(nn.Module):
    """Classify a known numeric ID into one of its learned text responses."""

    def __init__(self, number_count: int, response_count: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(number_count, 16)
        self.output = nn.Linear(16, response_count)

    def forward(self, number_ids: Tensor) -> Tensor:
        return self.output(self.embedding(number_ids))


def train_number_text_model(
    examples: Sequence[tuple[int, str]] | None = None,
    epochs: int = 500,
    learning_rate: float = 0.03,
) -> tuple[NumberTextModel, dict[str, list[int] | list[str]], float]:
    """Train a lookup-style classifier from numeric IDs to text responses."""
    examples = NUMBER_TEXT_EXAMPLES if examples is None else examples
    if not examples:
        raise ValueError("training examples must not be empty")
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if learning_rate <= 0 or not math.isfinite(learning_rate):
        raise ValueError("learning_rate must be a positive finite number")

    frame = pd.DataFrame(examples, columns=["number", "response"])
    if frame.isna().any().any():
        raise ValueError("training examples must not contain missing values")
    if not all(
        isinstance(number, (int, np.integer))
        and not isinstance(number, (bool, np.bool_))
        and isinstance(response, str)
        and response.strip()
        for number, response in frame.itertuples(index=False, name=None)
    ):
        raise ValueError("examples must contain integer numbers and non-empty text")
    if frame.groupby("number")["response"].nunique().gt(1).any():
        raise ValueError("each number must have exactly one response")

    numbers = sorted(int(number) for number in frame["number"].unique())
    responses = sorted(str(response) for response in frame["response"].unique())
    number_ids = {number: index for index, number in enumerate(numbers)}
    response_ids = {response: index for index, response in enumerate(responses)}
    number_to_response = dict(
        (int(number), str(response))
        for number, response in frame.itertuples(index=False, name=None)
    )
    inputs = trainer.tensor(
        [number_ids[number] for number in numbers],
        dtype=trainer.long,
    )
    targets = trainer.tensor(
        [response_ids[number_to_response[number]] for number in numbers],
        dtype=trainer.long,
    )

    trainer.manual_seed(0)
    model = NumberTextModel(len(numbers), len(responses))
    optimizer = trainer.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_function(model(inputs), targets)
        loss.backward()
        optimizer.step()

    metadata: dict[str, list[int] | list[str]] = {
        "numbers": numbers,
        "responses": responses,
    }
    return model, metadata, float(loss.item())


def save_number_text_model(
    model: NumberTextModel,
    metadata: dict[str, list[int] | list[str]],
    path: str | Path,
) -> None:
    trainer.save({"state_dict": model.state_dict(), "metadata": metadata}, path)


def load_number_text_model(
    path: str | Path,
) -> tuple[NumberTextModel, dict[str, list[int] | list[str]]]:
    saved = trainer.load(path, map_location="cpu", weights_only=True)
    metadata = saved["metadata"]
    numbers = metadata["numbers"]
    responses = metadata["responses"]
    model = NumberTextModel(len(numbers), len(responses))
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, metadata


def predict_text_for_number(
    model: NumberTextModel,
    metadata: dict[str, list[int] | list[str]],
    number: int,
) -> str:
    numbers = metadata["numbers"]
    responses = metadata["responses"]
    if number not in numbers:
        raise ValueError(f"number {number} was not included in the training data")

    model.eval()
    number_id = numbers.index(number)
    with trainer.no_grad():
        prediction = model(trainer.tensor([number_id], dtype=trainer.long))
    response_id = int(prediction.argmax(dim=1).item())
    return str(responses[response_id])


def main() -> int:
    parser = argparse.ArgumentParser(description="Train or run a local text model.")
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="train on a UTF-8 text file")
    train_parser.add_argument("corpus", type=Path)
    train_parser.add_argument("--output", type=Path, default=Path("my-model.json"))
    train_parser.add_argument("--order", type=int, default=4)

    generate_text = commands.add_parser("generate", help="generate character text")
    generate_text.add_argument("model", type=Path)
    generate_text.add_argument("--prompt", default="")
    generate_text.add_argument("--max-chars", type=int, default=200)
    generate_text.add_argument("--seed", type=int)

    train_numbers = commands.add_parser(
        "train-numbers", help="train the numeric next-value model on X"
    )
    train_numbers.add_argument("--output", type=Path, default=Path("next-number.pt"))
    train_numbers.add_argument("--epochs", type=int, default=1000)

    predict_number = commands.add_parser(
        "predict-number", help="predict the next numeric value"
    )
    predict_number.add_argument("model", type=Path)
    predict_number.add_argument("value", type=float)

    train_mappings = commands.add_parser(
        "train-mappings", help="train the number-to-text demo mappings"
    )
    train_mappings.add_argument(
        "--output", type=Path, default=Path("number-text-model.pt")
    )
    train_mappings.add_argument("--epochs", type=int, default=500)

    predict_text = commands.add_parser(
        "predict-text", help="predict text for a number seen during training"
    )
    predict_text.add_argument("model", type=Path)
    predict_text.add_argument("number", type=int)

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

# hathes

A small, private text model you can train on your own text. It runs locally,
uses only the Python standard library, and does not call an AI service.

This is a character-level n-gram model, not a large language model. Its output
is limited to patterns in the text it learns.

```python
from model import TextModel

model = TextModel(order=4)
model.train("your own text goes here\nanother example sentence")
print(model.generate("your prompt", max_chars=200, seed=1))
model.save("my-model.json")

loaded = TextModel.load("my-model.json")
print(loaded.generate("your prompt", max_chars=200))
```

Or train and generate from the command line:

```sh
python model.py train training.txt --output my-model.json
python model.py generate my-model.json --prompt "your prompt"
```

Put the text you want the model to learn in `training.txt`. Keep the corpus
private if it contains personal information; training runs locally.

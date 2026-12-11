# hathes

A small, private model project. The text model runs locally using only the
Python standard library, and the optional numeric model uses PyTorch.

The character-level n-gram text model is not a large language model; its output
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

Running `model.py` without arguments trains the numeric PyTorch model on `X`
and saves `next-number.pt`.

Put the text you want the model to learn in `training.txt`. Keep the corpus
private if it contains personal information; training runs locally.

## Train the PyTorch numeric model

`X` in `model.py` is the numeric sequence `[1, 2, ..., 10]`. The PyTorch model
trains on adjacent pairs (`1 -> 2`, `2 -> 3`, and so on) and predicts the next
number in a sequence. This demonstrates numeric regression; it does not train
the text generator or understand natural language.

```sh
python model.py train-numbers --output next-number.pt
python model.py predict-number next-number.pt 10
```

The second command should predict a value close to `11`. To train on your own
sequence, replace the values in `X` in `model.py`. Run these commands with a
Python interpreter that has PyTorch installed.

## Number-to-text demo

The demo mapping data in `NUMBER_TEXT_EXAMPLES` includes `890657 -> Hello`.
Train and query the classifier with:

```sh
python model.py train-mappings
python model.py predict-text number-text-model.pt 890657
```

This classifier memorizes numeric IDs and their example responses. It only
predicts IDs included in training; it is not a general language model. Replace
`NUMBER_TEXT_EXAMPLES` in `model.py` with your own number-and-response pairs.

When you enter a single English word in the browser app, Hathes displays its
letter code (`hello` becomes `85121215`) and looks up its definition using the
[Free Dictionary API](https://dictionaryapi.dev/), which provides Wiktionary
content under the license shown with each entry. This lookup sends the word to
that online service. Multi-word questions from the browser app always use Bing
web search.

## Chat-style RAG assistant

Install the Python dependencies with:

```sh
python -m pip install -r requirements.txt
```

### Browser app

Start the local app with Ollama running and the model downloaded:

```sh
ollama serve
# In another terminal:
ollama pull qwen2.5:0.5b
python app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser. The app
uses the same local knowledge files and Ollama model as the command-line chat.
Answers are read aloud automatically using a Google voice if your browser
provides one; otherwise, the app uses the browser's default voice and shows a
notice. This selects a Google-branded voice provided by the browser; it is not
Gemini-generated speech and does not require a Google API key. Use **Speak**
beside the message box to dictate a question; speech recognition depends on
browser support and may be processed by that browser's recognition service.
If voice typing is unavailable in the VS Code preview, open the app in Chrome
or Edge, allow microphone access, and ensure the browser can connect to its
speech-recognition service. After each answer, the app shows which uploaded
files were cited. Requests to create code or a game are sent directly to the
local model rather than web search; generated code blocks show a filename and
include a **Copy** button. Review and test generated code before running it
because the model can make mistakes. To create a vector image, explicitly ask
for one, such as “Create an image of a red car”; game and code requests alone
do not create images. Generated images appear in the conversation and can be
downloaded as SVG files. Image detail depends on the configured local model.
The first account becomes the site
administrator; on an existing database, the oldest account is promoted during
migration. Other people can join only with an invitation email and one-time
code created in the administrator dashboard. The code is shown once, so share
it privately; Hathes does not send email or verify mailbox ownership. The
dashboard shows approximate visitor and page-view counts using an anonymous
browser cookie and does not store visitor IP addresses. Each account has
private conversations and uploads; files placed directly in `knowledge/` are
shared. Sign in again to see saved conversations. Passwords are hashed in the
local SQLite database, and session cookies are HttpOnly. Choose any non-empty
password up to 1,024 characters; there is no minimum-length or complexity
requirement and no password-reset flow. The dashboard manages invitations and
traffic; change website code in the project and redeploy rather than editing
server code through the browser.
Web search is always enabled for multi-word
questions in the browser app, and those questions are sent to Bing. The app
displays this in the composer; there is no toggle.

All accounts and their private chat histories are stored in one SQLite
database. Chats are retained across restarts without a conversation-count or
message-count limit; each saved conversation is limited to 4 million
characters of serialized message data. The database defaults to
`knowledge/.hathes.sqlite3`. To place it on another persistent location, set
`HATHES_DATABASE` or pass `--database`. Render is configured to store it at
`/var/data/knowledge/.hathes.sqlite3` on its persistent disk. Back up this
database file regularly to protect chat history. To choose a port, knowledge
folder, model, or Ollama URL, pass `--port`, `--knowledge-dir`,
`--ollama-model`, or `--ollama-url`. The server binds to `127.0.0.1` by
default, keeping the app on this machine.

### Deploy to Render

The repository includes a Render Blueprint in `render.yaml`. Push the project
to GitHub, then in Render choose **New → Blueprint** and select that repository.
The Blueprint creates the web service, health check, and persistent disk for
uploaded files. Wait for the first build and deployment to finish.

The app server runs on Render, but the language model does not. Before chat
answers can work, configure `OLLAMA_URL` in the Render service's environment
with the base URL of a reachable Ollama-compatible service. The endpoint must
provide Ollama's `/api/chat` API and have the selected model available. If the
endpoint is protected by bearer-token authentication, set `OLLAMA_API_KEY` to
that token in Render's environment settings. Do not expose an unauthenticated
Ollama server to the public internet. `OLLAMA_MODEL` defaults to
`qwen2.5:0.5b`; change it if the remote service uses another model. After
setting environment variables, redeploy the service.

The Render web service needs outbound internet access for model requests,
Bing search, and dictionary lookups. Account/chat data and uploaded files are
stored on the Blueprint's persistent disk under `/var/data`. Each account has
private conversations and uploads; files placed directly in the shared
`/var/data/knowledge` folder are available to all accounts.

The RAG assistant retrieves evidence from your supported local documents and
Bing search, then asks a local Ollama language model to write a conversational
plain-language answer grounded in those sources, with a clear source list
displayed afterward. The browser app always searches Bing for multi-word
questions; command-line chat offers a local-only option. Install
[Ollama](https://ollama.com/). If its service is not already running, start it
in a separate terminal, then download the default model:

```sh
ollama serve
# In another terminal:
ollama pull qwen2.5:0.5b
python model.py ask "What does 890657 mean?"
python model.py chat
```

Running chat sends prompts and retrieved evidence to Ollama on your machine.
By default, the question is also sent to Bing for web search. Keep the question
and evidence local with:

```sh
python model.py ask --local-only "What does 890657 mean?"
python model.py chat --local-only
```

In local-only mode, if none of your files match a question, Ollama answers
from its built-in model knowledge and labels the response as unsourced. Add
shared `.txt`, `.md`, `.csv`, `.xlsx`, `.pdf`, and `.docx` files to
`knowledge/`, or add private files with the app's **Add files** button.
Uploaded files are stored separately for each account and included in that
account's local search. CSV and Excel files are indexed with row data and computed
column statistics such as minimum, maximum, average, median, and missing-value
counts. Ask questions about your tables in the chat to get a readable summary
grounded in those calculations. Files must be under 8 MB each; spreadsheets
are limited to 100,000 rows and 200 columns, and PDFs to 500 pages.

This adds document reading and retrieval; it does not train a new foundation
model or make the compact local model equivalent to Gemini or ChatGPT. Larger
installed Ollama models can improve answer quality, subject to your computer's
memory and speed. The assistant identifies itself as Hathes, created by
`v96631592-ctrl` on GitHub, and distinguishes that app from its underlying
Ollama language model. Questions asking for Hathes's name or creator receive
that configured identity directly instead of relying on the language model.

The default is the compact `qwen2.5:0.5b` model to reduce local memory use.
Use another installed Ollama model with `--ollama-model MODEL`, or a custom
local server URL with `--ollama-url URL`. Use `--knowledge-dir PATH` to search
a different folder. The included demo facts are in `knowledge/facts.txt`. If
Ollama is unavailable, the program reports how to start it or download the
selected model instead of silently pretending to generate an answer. Bing RSS
results are intended for personal, non-commercial use; check the search
provider's terms before using this in another setting.

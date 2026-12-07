# Forge

Forge is an app for making small language models on your own computer. You give it text and it cleans it, trains a model on it, lets you fine-tune and chat with the model, and tests it next to another one. It all runs locally. Once it is set up, the only time it goes online is when you import a model or a dataset from Hugging Face, or download benchmark questions.

The frontend is React and TypeScript. The backend is FastAPI and SQLite. The models are PyTorch.

## Start it

You need [uv](https://docs.astral.sh/uv/). Then run this from the project folder:

```bash
uv run --project server python scripts/start.py
```

That is the only command. The first run takes a while because it sets everything up by itself:

- a Python environment in `server/.venv` with every package Forge uses, the benchmark tools included
- the PyTorch build that fits your NVIDIA card, if you have one
- the web pages, built once. No Node.js on the computer? It downloads its own copy into `.node`
- the database

After that it starts in a few seconds and opens http://localhost:8000. Run the same command after you pull new code. It installs what is new and rebuilds the pages if they changed. If a page ever says something is not installed, starting Forge again puts it back.

No uv? `python scripts/start.py` does the same with pip. That way needs Python 3.11 or newer.

Things you can add to the command:

| Add this | What it does |
| :--- | :--- |
| `--rebuild` | builds the pages again |
| `--dev` | reloads the pages live while you work on the frontend |
| `--no-open` | does not open the browser |
| `--port 8001` | uses another port |
| `--host 0.0.0.0` | lets other computers on your network in, with a link that holds a token |
| `--no-setup` | skips the check and installs nothing |

On a server with no screen, run the same command over ssh. It prints the ssh line to type on your laptop and the link to open there.

One thing it cannot do for you. Some models on Hugging Face are gated, Llama for example. For those you accept the terms on huggingface.co with your own account, then sign in once on the computer:

```bash
uv run --project server hf auth login
```

## What is in it

There are seven pages.

- **Home** shows your totals, anything that needs a look, and what happened last.
- **Data** is where text comes in. Upload files or import a dataset from Hugging Face, then search, preview, move, reject or delete documents.
- **Train** makes a model. Say how many parameters you want or how many hours you have. Forge plans the shape and the settings, says why, and checks that it fits your graphics card. You can change every number. Each run gets its own page with the loss chart and the save points.
- **Models** lists every model you trained, fine-tuned or imported from Hugging Face. Import one here, then chat with it, fine-tune it or compare it.
- **Chat** talks to a model.
- **Compare** puts two models side by side. It has three tabs. Overview has the facts and bits per byte on the same text. Benchmarks has the scores. Answers has both models answering the same prompts.
- **Settings** shows each card's memory and runs a short speed test.

## Data

| Format | How it is read |
| :--- | :--- |
| TXT, Markdown | Text decoding |
| HTML | Trafilatura |
| PDF | pypdf |
| DOCX | Native OpenXML |
| JSON, JSONL | Text records |
| Images, scanned PDFs | OCR, if you add it (see below) |

Uploads are cleaned, and a file that is already in the collection is caught as a repeat.

Import from Hugging Face takes a dataset name, its configuration, split and column, and how many rows you want. The column can be plain text or conversations such as `messages`. It reads the dataset's own files one at a time, picks up where it stopped if you try again, and drops empty and repeated rows. A big import is grouped so the collection gets at most about 2,000 files.

You do not prepare anything by hand. Starting a training run makes what is missing:

- A snapshot, which is the cleaned documents saved as train.jsonl, validation.jsonl and manifest.json. Whole documents go to one side or the other, with a fixed seed. Small sources keep at least one document on each side. You can download it as a ZIP, and it keeps working after the source files are gone.
- A vocabulary, learned from the training side only. It can come out smaller than you asked for.
- A training set, which is train.bin, validation.bin and manifest.json. Tokens are unsigned 16-bit integers in little-endian order, or 32-bit for an imported model with a bigger vocabulary. Token 0 marks the end of each document.

A snapshot splits by file, so a few huge files make a poor validation split. Upload big text as many small files, about 1 MB each and up to 200 per upload. `scripts/split_text.py` does the cutting:

```bash
uv run --project server python scripts/split_text.py big.txt stories --size-mb 1
```

Measured with 313 MB of text in seven 45 MB files on Linux with no graphics card and 7 GB of memory: upload 56 s, snapshot 6 s, a 16,384 word piece vocabulary 39 s, and the training set 83 s for 69 million word pieces. An import of 500,000 rows, 390 MB of text, took 51 s and 626 MB of memory offline.

Reading images and scanned PDFs is the one part the start command leaves out, because most people do not need it. Add it once with:

```bash
uv pip install --python server/.venv -e "./server[ocr]"
```

## Training

- A model can be any size. Whether it fits is decided by the free memory on your graphics card, not by a fixed limit.
- To fine-tune, start from a model you trained or imported and pick full fine-tuning, LoRA or QLoRA. QLoRA needs an NVIDIA card. Conversations come from a `messages` column on Hugging Face or from an uploaded `.jsonl` file with a `messages` list on each line.
- The run page shows the loss and the validation loss while it trains, the speed and the time left. It has Stop, Resume and the save points.
- A resumed run ends with exactly the same weights as one that never stopped, because batches depend only on the seed and the step.
- Save points are written to a temporary file first and then moved into place, so a crash never leaves half of one. The best and the latest are kept.
- A run that goes NaN, runs out of card memory, fills the disk or gets cut off ends with its own plain reason.
- Each save point downloads from the run page as a zip with the weights, the shape and the vocabulary, after its checksum is checked. Export for Hugging Face writes a GPT-2 folder that transformers loads with the same logits.
- The hours on the Train page come from the speed test in Settings. With no speed test it says so and does not guess.

## Models from Hugging Face

A model is checked before anything downloads. It has to be safetensors only, with a config and a tokenizer. The commit is pinned, the licence is recorded, and Forge checks the room on the disk and whether the model fits the card. Each weight file is checked against the hub's sha256.

## Compare

- **Overview.** Size, vocabulary, training and loss of both models, and bits per byte measured on the same text.
- **Benchmarks.** Run them on one model or on both at once and read the scores side by side, each with a 95% interval and the chance level.
- **Answers.** The same prompts answered by both models with the same settings and seed. Type the prompts or keep them as a saved set.

About the benchmarks:

- There are 56, in sets: Quick look, Tiny models, Common sense, Reading and logic, Knowledge, Maths, Medicine and law, Following instructions, Other languages, Safety. Pick a set or single ones. A later run keeps the scores of earlier ones.
- Most need 100 million parameters, and the knowledge and medicine ones about 1 billion. Below that they are refused with the reason, because the score would be chance-level noise. BLiMP and WikiText run at any size.
- In ten of them the model writes its answer, GSM8K, TriviaQA and IFEval among them.
- You can add an exam of your own from a .jsonl file. It can have choices, an answer the reply must hold, or a marking guide that another model of about 1 billion parameters or more marks against.
- You can run any other task of the harness by name. Those are marked "Not checked by Forge".
- A run answers one benchmark at a time, so Stop keeps the scores so far and one that breaks does not lose the rest.
- Every answer is kept. See the wrong ones, compare two models question by question, and download the scores as CSV.
- Benchmarks that run code a model wrote are refused.
- A run can show solved examples first, lay the questions out as a chat, or only download the questions so a later run needs no internet.
- On a graphics card the model is held in half precision, so a model twice the size fits.

They run through EleutherAI's lm-evaluation-harness.

## From a terminal

For a graphics card with no browser, like a lab machine over ssh or a job queue, the `forge` command trains without the app open. It uses the same database and data folder, so a run started here shows up in the app like any other.

```bash
uv run --project server forge info                  # card, free memory, PyTorch
uv run --project server forge list                  # models, training sets, runs
uv run --project server forge speed-test --sequences 8
uv run --project server forge budget --params 135M --sequences 8 --hours 20
uv run --project server forge train --name main --data "my text" --params 135M
uv run --project server forge train --name main     # the same command resumes it
uv run --project server forge stop --name main
uv run --project server forge sweep --model "tiny" --set "main set" --steps 300 --lr 3e-4,6e-4,1e-3 --batch 8,16
uv run --project server forge bench --model "tiny"              # the quick look
uv run --project server forge bench --model "tiny" --set "Maths" --limit 100
```

- `budget` turns the hours you have into word pieces. That is the measured speed times the hours, keeping a tenth for validation checks and save points.
- `train` makes the run the first time and resumes it from its last save point after that, so one run can span several time-limited jobs. `--stop-after 3.5` saves and stops after 3.5 hours. Ctrl+C or the queue's stop signal also saves first.
- `sweep` makes short runs that differ only in learning rate and batch size and prints them ranked by validation loss.
- `bench` runs benchmarks and prints the scores. `--list` shows them all. `--get-only` downloads the questions for a later run with no internet.
- Other tools can ask a Forge model through the standard chat API at `http://127.0.0.1:8000/v1`. On a shared server the access token is the API key.
- The API docs are at `/api/docs`.
- To move your work to another computer, copy the whole `forge-data` folder.

Started with pip and no uv? The same command is at `server/.venv/bin/forge`, or `server\.venv\Scripts\forge` on Windows.

## Where it has been used

On a laptop with a 4 GB NVIDIA card and on a lab server with NVIDIA A100 cards: training from scratch, importing models from Hugging Face, fine-tuning, benchmarks and comparing. The automated tests use a stand-in for the card's driver tool and for the hub, so they run anywhere.

## Tests

Backend, from `server`:

```bash
uv run pytest
uv run ruff check .
uv run pyright
```

Frontend, from `web`:

```bash
npm ci
npm run lint
npm run format:check
npm test
npm run build
```

## License

Free to use, study, change and share for any non-commercial purpose under the [PolyForm Noncommercial License 1.0.0](LICENSE). Selling it or using it to make money is not allowed.

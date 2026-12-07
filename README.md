# 🇧🇷 RAG Travel Guide: Brazilian National Parks

[![RAG end-to-end](https://github.com/rodrigo-rac2/rag-brazil-national-parks/actions/workflows/rag-e2e.yml/badge.svg)](https://github.com/rodrigo-rac2/rag-brazil-national-parks/actions/workflows/rag-e2e.yml)

Ask in plain language what kind of trip you want, and get a recommendation grounded in real data about Brazil's national parks.

> **"I want to see humpback whales and go diving"** → *Parque Nacional Marinho dos Abrolhos, July to November*

This project implements the **Retrieval Augmented Generation (RAG)** pattern with my own dataset, as the lab project of the [LLMOps Specialization from Duke University](https://www.coursera.org/specializations/large-language-model-operations) on Coursera. It is based on the course's [Applied RAG notebook](https://github.com/alfredodeza/learn-retrieval-augmented-generation/blob/main/examples/3-applied-rag/embeddings.ipynb), with the wine dataset replaced by a curated list of 43 Brazilian national parks.

## How it works

```mermaid
flowchart LR
    Q[Question] --> E[Sentence Transformers<br/>all-MiniLM-L6-v2]
    D[(43 parks<br/>list of dicts)] --> E
    E --> V[(Qdrant<br/>vector search)]
    V -->|top 3 parks as context| L[LLM via OpenAI API<br/>Llamafile Phi-2]
    L --> A[Grounded answer]
```

1. **Data.** Each park is a dictionary with its name, state, region, biome, year established, description, activities and best time to visit ([`data/brazil_national_parks.json`](data/brazil_national_parks.json)).
2. **Embeddings.** Each park becomes one text and is embedded with Sentence Transformers (`all-MiniLM-L6-v2`, 384 dimensions).
3. **Vector database.** The vectors go into an in-memory **Qdrant** collection, with the full dictionary kept as payload.
4. **Retrieval.** The question is embedded and the 3 closest parks are returned by cosine similarity, optionally filtered by region.
5. **Generation.** The retrieved parks are sent as context to an LLM through the **OpenAI Python API**. By default that is Phi-2 running locally with **Llamafile**, but any OpenAI-compatible endpoint works.

### What I changed from the reference notebook

| | Reference notebook | This project |
|---|---|---|
| Data | 700 sampled wines from a CSV | 43 curated Brazilian national parks, written as a list of dictionaries |
| What gets embedded | the tasting notes only | name, location, biome, description, activities and best season |
| Search | vector search | vector search **plus a Qdrant payload filter** by region |
| Prompt | search results sent as an assistant message | results sent as context in the user message, with a system prompt that tells the model to answer only from them |
| Qdrant API | `recreate_collection` / `search` (deprecated) | `create_collection` / `query_points` |
| Packaging | notebook only | notebook, a reusable `ParksRAG` class and a command-line app |
| Verification | manual | GitHub Actions runs the app and the notebook end to end against a real Phi-2 llamafile |

## Project structure

```
├── data/brazil_national_parks.json   # the dataset: a list of dictionaries
├── rag_brazil_parks.ipynb            # step-by-step notebook (based on the course notebook)
├── rag.py                            # ParksRAG: indexing, search and answer generation
├── app.py                            # command-line app
├── scripts/start_llamafile.sh        # downloads and starts Phi-2 with Llamafile
└── .github/workflows/rag-e2e.yml     # end-to-end run in CI
```

## Run it

### 1. Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Start the LLM

**Option A: local LLM with Llamafile (no API key).** This downloads the Phi-2 llamafile (about 1.7 GB) the first time and serves an OpenAI-compatible API on `http://127.0.0.1:8080/v1`:

```bash
./scripts/start_llamafile.sh
```

On Windows, download the file from the [Phi-2 llamafile page](https://huggingface.co/jartine/phi-2-llamafile), rename it to end in `.exe` and run it with `--server --nobrowser --port 8080`.

**Option B: OpenAI or another OpenAI-compatible endpoint.**

```bash
export OPENAI_BASE_URL=https://api.openai.com/v1
export OPENAI_API_KEY=sk-...
export LLM_MODEL=gpt-4o-mini
```

### 3. Ask

```bash
python app.py "I want to see humpback whales and go diving"
python app.py --region North "I want a multi-day boat trip on a jungle river"
python app.py   # interactive mode
```

Or open the notebook:

```bash
jupyter notebook rag_brazil_parks.ipynb
```

### Use it from Python

```python
from rag import ParksRAG

rag = ParksRAG()
result = rag.ask("Where is it cold enough to see frost?", region="South")
print(result["answer"])
print([park["name"] for park in result["sources"]])
```

## Example output

These are real outputs from the [end-to-end CI run](https://github.com/rodrigo-rac2/rag-brazil-national-parks/actions/workflows/rag-e2e.yml), with Phi-2 running in Llamafile on a GitHub Actions runner (CPU only).

```text
$ python app.py "I want to see humpback whales and go diving"

Retrieved parks:
  0.501  Parque Nacional Marinho dos Abrolhos (BA)
  0.437  Parque Nacional Marinho de Fernando de Noronha (PE)
  0.384  Parque Nacional do Viruá (RR)

Answer:
Parque Nacional Marinho dos Abrolhos (BA, Northeast) is the best park for you. It is Brazil's first
marine national park and has the richest coral reefs in the South Atlantic. You can see humpback
whales here to breed and give birth, and enjoy scuba diving, snorkeling, whale watching and boat
trips. The best time to visit is July to November, when the whales are most active.
```

```text
$ python app.py --region North "I want a multi-day boat trip on a jungle river"

Retrieved parks:
  0.416  Parque Nacional de Anavilhanas (AM)
  0.407  Parque Nacional da Amazônia (PA, AM)
  0.372  Parque Nacional do Jaú (AM)

Answer:
I recommend Parque Nacional do Jaú (AM, North) for a multi-day boat trip on a jungle river. It is one
of the largest forest parks in South America and part of the UNESCO-listed Central Amazon Conservation
Complex. It protects an entire blackwater river basin, reached on multi-day boat trips from Manaus or
Novo Airão. Best time: all year; high water (May to July) allows canoeing in flooded forest.
```

The retrieval step does the heavy lifting: a 2.7B-parameter model running on a CPU gives focused, factual answers because it only has to reason over three relevant parks.

## Tech stack

- [Qdrant](https://qdrant.tech/) vector database (`qdrant-client`, in-memory mode)
- [Sentence Transformers](https://www.sbert.net/) with `all-MiniLM-L6-v2`
- [Llamafile](https://github.com/mozilla-ai/llamafile) running [Phi-2](https://huggingface.co/microsoft/phi-2) locally
- [OpenAI Python API](https://github.com/openai/openai-python) as the client for any OpenAI-compatible LLM

## About the data

The dataset covers 43 of Brazil's national parks across all five regions and the Amazon, Atlantic Forest, Cerrado, Caatinga, Pantanal, Pampa and marine biomes. It was compiled for this project from public information about each park (ICMBio, UNESCO). Descriptions are short summaries for travel recommendations, so check official sources before planning a trip.

## Credits

Built for the [LLMOps Specialization](https://www.coursera.org/specializations/large-language-model-operations) by Duke University. The starting point is [alfredodeza/learn-retrieval-augmented-generation](https://github.com/alfredodeza/learn-retrieval-augmented-generation).

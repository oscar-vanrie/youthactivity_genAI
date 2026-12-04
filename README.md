# YouthActivity

YouthActivity uses retrieval-augmented generation (RAG) and three specialized
LLM agents to create Dutch youth-activity guides from Chiro game sources. The
Streamlit prototype can export guides as Markdown or PDF and can optionally
generate a separate themed image.

## Requirements

- Python 3.13 (the version used for the current project environment)
- A Groq API key for the default LLM provider, or a configured alternative
- An internet connection the first time the embedding model is downloaded

Create and activate a virtual environment in PowerShell, then install the
project dependencies:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project root. This example uses the Groq model
reported as the best-performing option during project experiments:

```dotenv
LLM_PROVIDER=groq
LLM_MODEL=openai/gpt-oss-20b
GROQ_API_KEY=replace-with-your-key
```

Record the actual provider and model used for each final demo or evaluation.
The application also supports `gemini` and `openrouter` as `LLM_PROVIDER`
values; set the corresponding `GOOGLE_API_KEY` or `OPENROUTER_API_KEY` and
install the listed dependencies. If a cloud provider fails, generation tries
the local Ollama model `qwen3:8b`; install Ollama and pull that model if you
want this fallback. Never commit `.env` or real API keys.

Image generation is optional. It uses Gemini Nano Banana 2.1 when
`GOOGLE_API_KEY` is available, then Hugging Face Stable Diffusion 3 Medium when
`HUGGINGFACE_API_KEY` (or `HF_TOKEN`) is available, and finally Pollinations.
This feature requires an internet connection.
Generated activities can also create a visual step plan. By default, the
configured text LLM describes each scene and the app renders it as a numbered
vector illustration locally. To try Flux.1 schnell for richer step
illustrations, add both Cloudflare Workers AI values to `.env`:

```dotenv
CLOUDFLARE_ACCOUNT_ID=your-cloudflare-account-id
CLOUDFLARE_API_TOKEN=your-cloudflare-api-token
```

When either value is present, the app uses Flux for each step illustration;
both values are required. The account token needs permission to use Workers AI.
If neither value is set, local vector illustrations remain available. PNG and
PDF downloads use the displayed illustrations; SVG remains the vector version.
The separate optional theme illustration still uses the image providers
described above.

## Run the application

From the project root:

```powershell
streamlit run app/app.py
```

The app uses the checked-in processed chunks and ChromaDB database. To rebuild
them from the raw game data:

```powershell
python -m src.rag.chunker
python -m src.rag.vector_store
```

The vector-store step can take time because it computes embeddings.

## Evaluation and tests

Run the retrieval benchmark:

```powershell
python -m src.rag.evaluate
```

Run the focused unit tests for generation-output validation:

```powershell
python -m unittest discover -s tests -v
```

For an AI-assisted comparison of generation models, use at least two model IDs
supported by the configured `LLM_PROVIDER`, and specify a separate judge model:

```powershell
python -m src.generation.evaluate_models `
  --models "openai/gpt-oss-20b" "YOUR_SECOND_MODEL" `
  --judge-model "YOUR_INDEPENDENT_JUDGE_MODEL"
```

Set `--judge-provider` if the judge uses a different provider and its API key is
configured. The runner evaluates three fixed scenarios, records each activity,
source context, judge explanations and generation time, and writes a timestamped
JSON file under `data/eval/`. Runs that fall back to Ollama are marked and not
scored as the requested cloud model. The judge receives retrieved source text
and generated guides through its configured provider; only use providers
approved for this project. For every successful guide it makes an additional
judge-model call, so check provider quotas before starting.

The judge scores source fidelity, completeness, age/terrain fit and
actionability from 0 to 2, with a short explanation for each score. These are
AI-assisted estimates, not ground truth or a safety certification. Review the
outputs and scores manually before using them in the report or presentation.

The retrieval benchmark evaluates the search results, not the factual
correctness of generated activities. Review generated guides and safety advice
manually before using them.

Before submission, manually review at least three fixed scenarios, including
the proposal's forest activity for ages 8–10. For each run, save the brief,
retrieved source titles, generated guide and response time. Rate each item as
0 (not met), 1 (partly met) or 2 (met):

- Game rules and cited details match the retrieved sources.
- The guide includes the information a leader needs to run the activity.
- The age and terrain advice fits the selected scenario.
- No important contradictions or unsupported details were found.

Report the criteria, results and observed errors. Treat a small manual sample
as exploratory evidence, not proof that all generated activities are correct.

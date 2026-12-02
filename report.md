# YouthActivity: Grounded Activity Generation for Youth Leaders

## 1. Problem and goal

Youth leaders spend time preparing original activities that suit a group's age,
location and available materials. A general-purpose language model can produce
creative ideas, but may invent rules, omit practical details or give unsafe
advice. YouthActivity is a prototype that uses real youth-game descriptions as
retrieval sources, then generates a structured Dutch activity guide with
separate roles for game rules, storytelling and safety guidance.

The goal is to demonstrate a useful, explainable workflow, not to replace a
leader's judgment. Generated rules should be checked against their cited
sources, and a leader must inspect the location and safety advice before using
an activity.

## 2. Data and retrieval

We collected 2,442 game entries from Chiro's online game archive. The records
contain a title, description, source URL and available metadata such as age,
duration, terrain, player count, game type, themes and materials. Preprocessing
removes placeholder values and parses age ranges into numeric bounds. The raw
records and processed chunks are retained in the project so the pipeline can
be inspected and rebuilt.

Each game is stored as one chunk rather than split into arbitrary text
windows. This keeps its rules and win condition together; a metadata header
also makes age and terrain information available to retrieval. We embed the
chunks locally with `intfloat/multilingual-e5-base` and store them in
ChromaDB. E5's expected `passage:` and `query:` prefixes are used for documents
and queries respectively.

Search combines dense vector ranking with BM25 keyword ranking using
Reciprocal Rank Fusion (RRF, constant 60). Age and terrain constraints are
applied after ranking within a candidate pool of up to 300 records. The UI
allows leaders to select age, terrain and the number of source games.

## 3. Generation architecture

The retrieved games are passed to three specialized agents:

1. **Game Rules Agent** writes the activity structure, team setup, win
   condition, steps and tangible materials. Source-based statements carry
   `[Spel N]` references; unavailable details are identified instead of being
   filled in as facts.
2. **Storyteller Agent** adds a short theme or narrative while keeping invented
   framing separate from source-based rules.
3. **Safety & Age Agent** distinguishes safety information present in sources
   from practical advice for the selected age and terrain.

The Game Rules Agent runs first. The Storyteller and Safety & Age Agents then
run concurrently, using the same retrieved context and rules draft. Materials
were initially planned as a fourth agent, but are handled by the Game Rules
Agent to reduce duplicated work and model calls.

The generation layer uses LangChain and can select a provider and model with
`LLM_PROVIDER` and `LLM_MODEL`. Experiments documented during development found
that `openai/gpt-oss-20b` via Groq produced useful structured output after
response extraction and prompts were adjusted. The code also supports a local
Ollama fallback (`qwen3:8b`). The provider's default model can differ from the
model used in an experiment, so the actual model and provider used for the
final demo should be recorded with the results.

The Streamlit interface provides scenario presets, filters, agent-labelled
output and Markdown/PDF downloads. An optional image step uses an LLM to write
an image prompt and requests a themed illustration from FLUX through Hugging
Face or the Pollinations endpoint. The image is downloaded separately; it is
not currently embedded in the activity PDF. The proposed Google Drive/MCP
export was not implemented.

## 4. Evaluation

Retrieval was evaluated with a manually labelled set of 19 Dutch queries. A
fresh hybrid run against a temporary copy of the current ChromaDB reported
Hit@3 **0.316**, MRR **0.281**, Precision@3 **0.211**, Recall@3 **0.289** and
nDCG@3 **0.289**. Filter compliance was **1.000**: there were no violations
among the one returned result from two filtered queries, so this check has a
small sample size. Earlier dense and hybrid scores used different relevance
labels and should not be compared as if measured on an unchanged benchmark.

Manual inspection of realistic queries found that retrieved games were often
usable starting points, but uncovered two limitations: different wording can
hide relevant mechanics from retrieval, and some source pages do not contain
enough detail to run the game. The evaluator checks ranking quality and
age/terrain filter compliance; these metrics do not measure whether a
generated activity is factually correct or safe.

The generator includes automatic checks for missing required sections,
unsupported numbers in cited rules and some duration conflicts. These checks
are warnings, not proof of correctness. An optional LLM citation-check pass is
available, but is off by default because it added latency and sometimes
produced false positives. Exploratory tests across different briefs, ages and
terrains also exposed occasional contradictions and phrasing errors. A final
manual review of complete generated guides remains necessary. An AI-assisted
model-comparison runner now evaluates the same three scenarios with a separate
judge model using four 0–2 criteria and records explanations and generation
time. It has not yet been run for the final model comparison; judge scores are
subjective estimates and require human review.

## 5. Limitations and conclusion

YouthActivity demonstrates a working combination of RAG, hybrid retrieval,
specialized agents and optional diffusion-based image generation. It provides
source references and separates creative additions from retrieved rules, but
the system can still miss sources or generate inconsistencies. The safety
agent cannot inspect every real-world hazard, so its output explicitly
requires review by a responsible leader.

Before submission, the team should run and record a final end-to-end demo,
review several generated activities using consistent criteria, and report the
actual model configuration and observed results. MCP/Google Drive integration
remains a proposal item rather than a delivered feature; the implemented local
Markdown and PDF exports cover the prototype's current export workflow.

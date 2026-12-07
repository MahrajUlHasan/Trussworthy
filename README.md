# Trussworthy

An agentic AI copilot for BIM models in the open IFC format. It answers questions about a building model with citations,
classifies generic `IfcBuildingElementProxy` elements, and checks design rules.

**Status:** milestones 1–6 of 9. IFC files are parsed into a SQLite element table; an element classifier is trained,
tracked in MLflow and served over an API; questions about a model are answered by an LLM from retrieved elements
(hybrid search, reranking, a confidence gate), with every citation checked in code; and a LangGraph supervisor routes
questions to four tool-using agents (SQL, classifier, rule checks, search). Failed rule checks get LLM-drafted fixes
that wait for a person's approval. An evaluation script scores search, answers and agents on golden questions and
fails when quality drops below set thresholds. Cloud deployment, CI/CD and monitoring come next.

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Answering questions (`/ask`, `/chat`, `evaluate --answers`) needs a free Gemini API key from Google AI Studio. Put it in a
`.env` file at the repo root, which git ignores:

```bash
GEMINI_API_KEY=<your key>
```

## Ingest IFC files

```bash
python -m trussworthy.ingest path/to/model.ifc [more.ifc ...] --db data/elements.db
```

Each file becomes one model in the `elements` table, keyed by its file name. Ingesting a file again replaces that model's rows.
Openings and other feature elements are skipped.

| Column | Meaning |
|---|---|
| `model_id` | File name without the extension |
| `global_id` | IFC GlobalId |
| `ifc_class` | Entity class, e.g. `IfcWall` |
| `name`, `type_name`, `predefined_type` | From the element and its type object |
| `storey`, `storey_elevation_m` | Containing storey, found through aggregates; elevation in meters |
| `materials` | Material names, including ones inherited from the type |
| `psets` | Property and quantity sets as JSON, including inherited ones, in the model's own units |
| `length_m`, `width_m` | Longer and shorter side of the element's footprint, measured along its own axes so rotation doesn't matter |
| `height_m`, `z_min_m` | Vertical extent and lowest point in world coordinates |
| `area_m2`, `mesh_vertices` | Surface area and number of points of the element's mesh |
| `n_openings`, `fills_opening` | Openings cut into the element; whether it sits in an opening (doors, windows) |
| `n_connections` | Elements it is explicitly connected to |
| `n_parts`, `part_of_assembly` | Parts it is assembled from (roofs, stairs); whether it is part of an assembly |
| `overall_width_m`, `lining_thickness_m` | Doors and windows: IFC `OverallWidth` and the lining (frame) thickness, when the model gives it |

Sizes come from the element's body geometry with openings ignored. Elements without a body get empty sizes. There is no
volume column: many real meshes are open, and mesh volume is meaningless for them.

Put IFC files under `data/`, which git ignores.

## Train the element classifier

```bash
python -m trussworthy.train --db data/elements.db
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse the runs at http://127.0.0.1:5000
```

The classifier predicts an element's IFC class from its size and shape ratios, height above the storey, mesh detail,
relationships (openings, connections, assemblies), materials and, optionally, its name and type name. It never sees
the class itself, the type's class, the predefined type or property set names, since those give the answer away.
Classes need at least 30 examples in at least 2 buildings.

Each setup is scored with 5-fold cross-validation grouped by building, so the model is always tested on buildings it
has not seen. The run logs its metrics, a per-class report, the fitted model, per-class confidence thresholds and its
guesses for the generic `IfcBuildingElementProxy` elements to MLflow.

Classes too rare to learn on their own (curtain-wall plates, ramps, chimneys, ...) are pooled into one `Other` class,
so the model can lean towards "none of the known classes".

Results on the 15 sample models (15 known classes + `Other`, 9,020 elements, held-out buildings):

| Model | Features | Macro-F1, known classes | Accuracy | Confident suggestions |
|---|---|---|---|---|
| Logistic regression | no names | 0.43 | 0.59 | 38% of elements, 95% right |
| Logistic regression | + names | 0.55 | 0.71 | 35% of elements, 98% right |
| Gradient boosting | no names | **0.56** | **0.73** | 49% of elements, 94% right |
| Gradient boosting | + names | 0.53 | 0.73 | 46% of elements, 97% right |
| PyTorch network (256 → 128) | no names | 0.45 | 0.62 | 44% of elements, 96% right |
| PyTorch network (256 → 128) | + names | 0.54 | 0.69 | 52% of elements, 95% right |

The PyTorch network trails gradient boosting, which is common for tabular data of this size. The first baseline, with
sizes and materials only, reached 0.50 macro-F1 and 0.62 accuracy. Walls (0.93 F1), windows
(0.88), furniture (0.84) and doors (0.82) are reliable; columns, railings and flow terminals are not.

The model is overconfident on unseen buildings, so raw confidence is not trusted. Instead, each class gets its own
threshold: the lowest confidence at which held-out predictions of that class were right at least 85% of the time.
Classes that never reach 85% (beams, columns, railings, slabs, stairs, windows) are never suggested; the element is
marked unsure instead.

Many proxies in the sample models are things outside the known classes: cabinet handles, solar panels, cars, trees
and people. The `Other` class is too thin to recognise them directly (its own F1 is near 0), but it lowers the model's
confidence on unfamiliar objects. Checked against the proxies' type names, confidently wrong suggestions dropped from
about 320 to about 120: solar panels and cars now come back unsure instead of "furniture". Cabinet handles are still
confidently called flow terminals.

## Search the elements

```bash
python -m trussworthy.retrieval --db data/elements.db --index data/qdrant   # about 35 minutes on a laptop CPU
python -m trussworthy.evaluate --rerankers <fastembed cross-encoders>      # the search ablation, logged to MLflow
```

Each element becomes a short text card (class, name, type, storey, materials, size, relationships and standard
`Pset_*` properties). The class is written both as words and as its IFC name, e.g. `stair (IfcStair)`. Every card
gets two vectors in a local Qdrant index: a dense one from `jinaai/jina-embeddings-v2-base-de`, a German-English
embedding model, and a BM25 keyword vector. A search is always limited to one model and runs in three steps:

1. **Hybrid search**: dense and keyword search run side by side, and their results are merged with Reciprocal Rank
   Fusion (RRF). Keep the top 30.
2. **Rerank**: the cross-encoder `jinaai/jina-reranker-v2-base-multilingual` reads the question with each of the 30
   cards and rescores them. Keep the top 6.
3. **Confidence gate**: if even the best reranker score is low, answer "not enough evidence" instead of asking the LLM.

`eval/golden.jsonl` holds 51 questions about three buildings: 42 with answers and 9 that the building can't answer
(an elevator in a two-storey house; "Find the chairs" in a house with no furniture, although the same question has an
answer in the office). The right answers are defined as an SQL condition on the element table, so they are exact and
can be re-checked at any time. Search is scored with hit@5, MRR@10 and nDCG@5 on the 42, without any LLM calls. The
evaluation builds its own in-memory index of just those three buildings, so it doesn't need the full index.

**Ablation** (the same 42 questions; reranking time is for 30 cards on a laptop CPU):

| Search | Reranker | hit@5 | MRR@10 | nDCG@5 | Rerank time |
|---|---|---|---|---|---|
| Dense | none | 0.86 | 0.78 | 0.73 | |
| Hybrid (dense + BM25) | none | **0.88** | 0.82 | 0.74 | |
| Hybrid | `ms-marco-MiniLM-L-6-v2` (English) | 0.86 | 0.80 | 0.75 | 0.4 s |
| Hybrid | `jina-reranker-v2-base-multilingual` (used) | 0.86 | 0.84 | **0.82** | 2.4 s |
| Hybrid | `bge-reranker-v2-m3` (int8) | **0.88** | **0.85** | 0.81 | 4.2 s |

Keyword search finds exact words the dense model blurs ("aluminium"). The multilingual rerankers mostly improve the
order: nDCG@5 rises from 0.74 to 0.82, so more of the top 5 are right answers, which matters because the LLM sees
the top 6. They also fixed two questions nothing else could: "Which walls are load-bearing?" and "Show the windows on
the second upper floor". The Jina reranker ranks as well as BGE in a little over half the time. The six questions it
still misses include German technical terms (`Pfette`, `Stahlbeton`) and "Which elements are in the basement?", where
the storey is called `Keller`.

**The confidence gate is a weak signal on its own.** Reranker scores for unanswerable questions overlap with those of
answerable ones: a cut-off that catches all 9 unanswerable questions also blocks 15 of the 42 answerable ones. The gate
is therefore set leniently, at the score that still lets 90% of answerable questions through (it then catches 5 of the
9), and the LLM is the second check: it is told to say so when the cards don't answer the question.

Embedding models compared before the ablation (dense search only):

| Embedding model | Class in cards | hit@5 | MRR@10 | nDCG@5 | hit@5, KIT office |
|---|---|---|---|---|---|
| `bge-small-en-v1.5` (English, 384 numbers) | `IfcStair` | 0.74 | 0.68 | 0.66 | 0.36 |
| `bge-small-en-v1.5` | `stair (IfcStair)` | 0.74 | 0.72 | 0.69 | 0.55 |
| `paraphrase-multilingual-MiniLM-L12-v2` (50 languages, 384) | `stair (IfcStair)` | 0.79 | 0.77 | 0.72 | 0.73 |
| `jina-embeddings-v2-base-de` (German-English, 768) | `stair (IfcStair)` | **0.86** | **0.78** | **0.73** | **0.82** |

The English model could not connect English questions to German labels ("chairs" and `Stuhl`, "basement" and
`Keller`). Writing class names as words fixed "Where are the stairs?" but lost two other questions, so hit@5 stayed
level while the ranking improved. The German-English model fixes most of the language misses. It costs about four
times the embedding time of `bge-small` and ranks the English Duplex worse (nDCG@5 0.76 instead of 0.86 on that
building), although it still finds a right answer for the same share of Duplex questions. With 42 questions, one
question moves hit@5 by 0.024, so small differences are noise.

## Answer questions

`POST /ask` (see the API below) runs the search pipeline, then `gemini-3.8-flash` answers from the 6 retrieved cards
only. Every element it mentions must be cited as `[E:<GlobalId>]`, and code removes any citation that wasn't among the
retrieved cards. Card text is escaped and marked as data in the prompt, since IFC names are free text.

```bash
python -m trussworthy.evaluate --answers    # all 51 golden questions through the full pipeline and Gemini
```

This checks every answer's citations against the golden SQL, with no LLM judge. Latest run:

| | |
|---|---|
| Answerable questions answered | 36 of 42 (86%) |
| Cited elements that are right answers | 94% |
| Unanswerable questions declined | 9 of 9 (5 by the gate, 4 by the LLM) |
| Citations to elements that weren't retrieved | 0 |

The six answerable questions without an answer are the four the gate blocks and two where search missed the right
elements and Gemini said so instead of guessing. The 94% comes from two other search misses, where Gemini said
"none of these cards match" but still cited the cards it was shown. Answers vary a little between runs, since Gemini
runs at its default temperature.

## Check design rules

Four checks run on one model at a time. Each rule has a written definition (what it checks, why, and its basis) that
answers and fixes cite as `[R:<rule_id>]`.

| Rule | Fails when | Failing elements in the 15 models |
|---|---|---|
| `door-width` | A door's clear width (`OverallWidth` minus the lining on both sides) is under 0.90 m, a configurable default. Without lining data the overall width is used and the finding is marked as an estimate | 170 doors in 6 models, 130 of them estimates |
| `wall-fire-rating` | A wall has no `FireRating` in `Pset_WallCommon` | 2,632 walls |
| `no-storey` | An element is not contained in any storey | 25 elements, all in the buildingSMART certification files |
| `proxy` | An element is a generic `IfcBuildingElementProxy` | 584 proxies |

A fifth check, spaces without a name or area, needs `IfcSpace` rows, which the parser doesn't extract yet.

For each failing rule, Gemini drafts one fix from the rule definition and up to 8 failing elements, one per element type,
so that a fix can target the type instead of every element. Proxy elements come with the classifier's suggestion.
Citations in the draft are checked like answers. The draft is stored as a **pending proposal**, and nothing counts as
fixed until a person approves it:

```bash
curl "http://127.0.0.1:8000/proposals?model_id=Duplex_A_20110907&status=pending"
curl -X POST http://127.0.0.1:8000/proposals/1 -H "Content-Type: application/json" \
  -d '{"status": "approved", "note": "Swap the 762 mm types for 915 mm"}'
```

A decision is final and timestamped (a second decision returns 409). `status=approved` lists the approved issues, which
is the export. The IFC file itself is never changed. A rejected fix is drafted again the next time the rules run.

## Ask the agents

`POST /chat` hands the question to a LangGraph supervisor. Each turn it calls one agent, reads the result, and either
calls another or finishes with a cited answer:

| Agent | Tool | Used for |
|---|---|---|
| `sql` | Writes one SQLite query from the table schema and runs it | Counts, lists, sizes, anything exact |
| `search` | The search pipeline from `/ask`, with the same confidence gate | Questions by meaning, where no exact filter fits |
| `classifier` | The trained classifier and its per-class thresholds | What proxy elements probably are |
| `rules` | The four rule checks and the fix drafter | What fails and what to fix |

The LLM writes the SQL from the user's question, so it runs on an in-memory copy of that one model's rows, with only
reads allowed, a 5-second limit, and at most 50 rows returned, with the exact row count and a flag when the result
was cut. The supervisor gets at
most 4 agent calls per question. Citations in the answer must come from what the agents returned; others are removed
and listed in `invalid_citations`. Agent calls use Gemini's low thinking level.

A smoke test of 10 questions over 6 models (counts, door widths, fire ratings, proxies, rules, a missing elevator, a
question in German) sent every question to a fitting first agent, and the answers matched the data after one fix: the
supervisor had reported 50 walls when an SQL list was cut at 50 rows out of 57, which led to the truncation flag. Low
thinking cut the median answer time from 33 s to 11.5 s (slowest 20 s) with the same routing. Questions that need
several agents, or the first rules check on a model (one Gemini draft per failing rule), take longer. The measured
evaluation is in the next section.

```bash
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
  -d '{"question": "Which design rules fail in this model, and what should we fix?", "model_id": "Duplex_A_20110907"}'
```

```json
{"answer": "Two design rules fail in this model:\n\n1. [R:door-width] (Door clear width): 12 doors fail due to having clear widths below the 0.90 m requirement (e.g., [E:1aj$VJZFn2TxepZUBcKp$i], ...). The proposed fix is to update the door type widths in the authoring tool or replace them with compliant door types.\n\n2. [R:wall-fire-rating] (Wall fire rating): 57 walls lack the `FireRating` property in `Pset_WallCommon` ... \n\nBoth drafted fixes currently wait for a person's approval.",
 "invalid_citations": [],
 "steps": [{"agent": "rules", "task": "Run all design-rule checks on the model and draft fixes.",
            "result": [{"rule_id": "door-width", "title": "Door clear width", "failing": 12,
                        "examples": [{"global_id": "1aj$VJZFn2TxepZUBcKp$i", "finding": "clear width 0.76 m (estimate: no lining data)"}, ...],
                        "proposal": {"id": 1, "status": "pending", "fix": "To resolve the clear width violations under [R:door-width], update the door types ..."}}, ...]}]}
```

## Evaluate

```bash
python -m trussworthy.evaluate             # search ablation on the golden questions; no LLM calls, ~4 min
python -m trussworthy.evaluate --answers   # /ask on the 51 golden questions, ~12 min
python -m trussworthy.evaluate --agents    # /chat on 71 questions, with an LLM judge, ~20 min
```

Each mode logs its runs to MLflow and compares its metrics with [`eval/thresholds.json`](eval/thresholds.json). If any
metric misses, it exits with code 1, so it can fail a CI build. The thresholds sit about one question below the
measured results, so a single noisy question doesn't fail a build.

The agent run uses the 51 golden questions plus the 20 in `eval/agents.jsonl`: counts, rule checks, proxy
classification and a two-part question, over 7 models. Each question lists the agents that are a right first call.
Count questions pass when the answer contains the right number, which comes from the question's SQL. An LLM judge
(Gemini) checks whether every claim in an answer is backed by what the agents returned. The agents run as the API runs
them, on a copy of the database, so the drafted fixes don't touch the real one.

| Metric | First run | Final run | Gate |
|---|---|---|---|
| Routing: first agent is a right one | 100% | 98.6% (70/71) | ≥ 95% |
| Exact counts | 13/14 | 13/13 | ≥ 84% |
| Answerable questions answered with citations | 95.8% | 95.9% | ≥ 90% |
| Cited elements that are right answers | 97.0% | 97.1% | ≥ 93% |
| Unanswerable questions declined | 9/9 | 9/9 | ≥ 75% |
| Citations removed as invalid | 3.5% | 0% | ≤ 2% |
| Faithfulness (LLM judge) | 94.4% | 98.6% | ≥ 93% |
| Agent calls per question | 1.78 | 1.58 | |
| Answer time, median / 95th percentile | 11.4 / 26.6 s | 13.1 / 26.9 s | p95 ≤ 40 s |

The first run failed the gate, and the misses showed three problems:
- **Real citations were removed.** The citation check only knew the `global_id` column, so ids that came back as
  `GROUP_CONCAT(global_id)` were stripped. That also made two good answers look like refusals. A citation now counts
  as valid when its id appears anywhere in what the agents returned.
- **Miscounted lists.** The supervisor counted long lists itself and got it wrong ("18 roof slabs" for 21), and a
  prompt rule didn't stop it. SQL results now carry the exact row count.
- **A mislabelled question.** "Do the walls have a fire rating?" was marked as a count question, so a correct "none
  of them" failed the number check.

In the final run, the one routing miss and one of the two unanswered questions were a single request that failed on a
dropped connection, which counts as wrong. The other unanswered question asked for purlins in a German model, where
they are called `Pfette`, and the SQL agent only searched English words. On the 42 answerable golden questions, `/chat`
answered 40 with 96% of citations right, against 36 and 94% for `/ask`, because SQL can list every match where search
returns six cards. The judge is the same Gemini model that wrote the answers, so it may be lenient. Every answer it
flagged across the three runs, apart from the failed request, was checked by hand and had a real problem: a wrong
count, or a claim about all rows when only the first 50 were shown.

## Serve the API

```bash
uvicorn trussworthy.api:create_app --factory    # run from the repo root; docs at http://127.0.0.1:8000/docs
```

The API serves the finished MLflow run with the best known-class macro-F1; set `MODEL_RUN_ID` to pin another run.
`/ask` and `/chat` need the full search index (`python -m trussworthy.retrieval`) and load its models on the first
question, which takes a few seconds and about 2 GB of memory. `/chat` and `/proposals` also read and write
`data/elements.db`.

```bash
curl -X POST http://127.0.0.1:8000/classify -H "Content-Type: application/json" \
  -d '[{"materials": "Concrete", "length_m": 6, "width_m": 0.2, "height_m": 3, "z_min_m": 0, "storey_elevation_m": 0, "n_openings": 2}]'
```

Each element is answered with its most likely class, the model's confidence, and `sure`, which is true only when the
confidence passes that class's threshold:

```json
[{"label": "IfcWall", "confidence": 0.99, "sure": true}]
```

`GET /health` returns the run being served and its classes.

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Where are the sinks?", "model_id": "Clinic_Architectural"}'
```

```json
{"answer": "The model contains counter tops with sink holes on the following storeys:\n* First Floor: five counter tops ([E:0tIhQ6hmz02e5gznEed5gM], ...)\n* Second Floor: one counter top ([E:1WxvZRhNH0OPt6rkEt3QzF]).",
 "abstained": false,
 "citations": [{"global_id": "0tIhQ6hmz02e5gznEed5gM", "ifc_class": "IfcFurnishingElement", "storey": "First Floor", "text": "furnishing element (IfcFurnishingElement) ..."}, ...],
 "invalid_citations": []}
```

A question the model can't answer ("Where is the swimming pool?") comes back with `"abstained": true` and "There is
not enough evidence in this model to answer that." After the first question, answers take 3–7 seconds on a laptop:
about 2.5 for reranking, the rest for Gemini.

## Data sources

The sample models are not stored in this repo. They are used unmodified, from these sources:

| Files | Source | License |
|---|---|---|
| `Duplex_A_20110907.ifc` | BSI (2020) "Duplex Apartment Test Files," buildingSMART International, [Community-Sample-Test-Files](https://github.com/buildingsmart-community/Community-Sample-Test-Files) | CC BY 4.0 |
| `Clinic_Architectural.ifc`, `Clinic_Structural.ifc` | BSI (2020) "Medical-Dental Test Files," buildingSMART International, [Community-Sample-Test-Files](https://github.com/buildingsmart-community/Community-Sample-Test-Files) | CC BY 4.0 |
| `1807_EP_AR_v18.ifc` | © Esplan, [Community-Sample-Test-Files](https://github.com/buildingsmart-community/Community-Sample-Test-Files) | CC BY 4.0 |
| `Building-Architecture.ifc`, `Building-Structural.ifc`, `Building-Hvac.ifc`, `Building-Landscaping.ifc` (IFC4 versions) | © buildingSMART International Ltd., [Certification-datasets](https://github.com/buildingSMART/Certification-datasets) | CC BY 4.0 |
| `BasicHouse.ifc`, `AdvancedProject.ifc`, `LargeBuilding.ifc`, `TallBuilding.ifc` | © 2020 André Wisén, [bim-whale-ifc-samples](https://github.com/andrewisen/bim-whale-ifc-samples) | MIT |
| `AC20-FZK-Haus.ifc`, `AC20-Institute-Var-2.ifc`, `AC-20-Smiley-West-10-Bldg.ifc` | Karlsruhe Institute of Technology (KIT), [KIT IFC Examples](https://www.ifcwiki.org/index.php?title=KIT_IFC_Examples) | Not stated by the source |

Together they give 9,604 elements in 15 models, including 584 generic `IfcBuildingElementProxy` elements.

## Tests

```bash
ruff check .
pytest
```

The tests build small IFC2X3 and IFC4 models in code, so they need no sample files.

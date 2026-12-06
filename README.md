# Trussworthy

An agentic AI copilot for BIM models in the open IFC format. It answers questions about a building model with citations,
classifies generic `IfcBuildingElementProxy` elements, and checks design rules.

**Status:** milestone 3 of 9. IFC files are parsed into a SQLite element table, an element classifier is trained,
tracked in MLflow and served over an API, and elements can be searched by meaning. LLM answers with citations,
agents and cloud deployment come next.

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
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
python -m trussworthy.retrieval --db data/elements.db --index data/qdrant   # about 30 minutes on a laptop CPU
python -m trussworthy.evaluate [--model <fastembed model>]                 # scores eval/golden.jsonl, logs to MLflow
```

Each element becomes a short text card (class, name, type, storey, materials, size, relationships and standard
`Pset_*` properties). The class is written both as words and as its IFC name, e.g. `stair (IfcStair)`. The cards are
embedded with `jinaai/jina-embeddings-v2-base-de`, a German-English model, through fastembed and stored in a local
Qdrant index; every search is limited to one model.

`eval/golden.jsonl` holds 42 questions about three buildings. The right answers for each question are defined as an SQL
condition on the element table, so they are exact and can be re-checked at any time. Retrieval is scored with hit@5,
MRR@10 and nDCG@5, without any LLM calls. The evaluation builds its own in-memory index of just those three buildings,
so it doesn't need the full index and finishes in a few minutes.

Results (dense search, all 42 questions):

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
building), although it still finds a right answer for the same share of Duplex questions. With 42 questions, one question moves hit@5 by 0.024, so small differences are noise.

Per building, with `jina-embeddings-v2-base-de`:

| Building | Labels in | hit@5 | MRR@10 | nDCG@5 |
|---|---|---|---|---|
| Duplex (Revit) | English | 0.89 | 0.82 | 0.76 |
| KIT house (Archicad) | German | 0.83 | 0.72 | 0.69 |
| KIT office (Archicad) | German | 0.82 | 0.76 | 0.73 |

Six questions still miss. Two combine conditions ("interior walls on the upper floor"; "windows on the second upper
floor", where it finds the storey but returns doors), one depends on a property near the end of long cards
("load-bearing walls"), and three are about terms and materials it doesn't match (purlins named `Pfette`, aluminium,
reinforced concrete). Keyword search, reranking and the SQL agent planned next suit these better than a single vector.

## Serve the classifier

```bash
uvicorn trussworthy.api:create_app --factory    # run from the repo root; docs at http://127.0.0.1:8000/docs
```

The API serves the finished MLflow run with the best known-class macro-F1; set `MODEL_RUN_ID` to pin another run.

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

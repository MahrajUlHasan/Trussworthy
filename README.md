# Trussworthy

An agentic AI copilot for BIM models in the open IFC format. It answers questions about a building model with citations,
classifies generic `IfcBuildingElementProxy` elements, and checks design rules.

**Status:** milestone 1 of 9. IFC files can be parsed into a SQLite element table. ML, retrieval, agents and cloud deployment come next.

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

Sizes come from the element's body geometry with openings ignored. Elements without a body get empty sizes. There is no
volume column: many real meshes are open, and mesh volume is meaningless for them.

Put IFC files under `data/`, which git ignores.

## Train the element classifier

```bash
python -m trussworthy.train --db data/elements.db
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse the runs at http://127.0.0.1:5000
```

The classifier predicts an element's IFC class from its size, height above the storey, materials and, optionally, its
name and type name. It never sees the class itself, the type's class, the predefined type or property set names, since
those give the answer away. Classes need at least 30 examples in at least 2 buildings.

Each setup is scored with 5-fold cross-validation grouped by building, so the model is always tested on buildings it
has not seen. The run logs its metrics, a per-class report, the fitted model and its guesses for the generic
`IfcBuildingElementProxy` elements to MLflow.

Baseline on the 15 sample models (15 classes, 8,781 elements, held-out buildings):

| Model | Features | Macro-F1 | Accuracy |
|---|---|---|---|
| Logistic regression | sizes, materials | 0.29 | 0.40 |
| Logistic regression | + names | 0.47 | 0.58 |
| Gradient boosting | sizes, materials | **0.50** | **0.62** |
| Gradient boosting | + names | 0.45 | 0.58 |

Names help the linear model but hurt gradient boosting, which overfits to naming conventions that change from one
author to the next. Doors, windows, footings and walls score 0.70 to 0.79 F1; roofs, coverings and flow terminals are
still weak.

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

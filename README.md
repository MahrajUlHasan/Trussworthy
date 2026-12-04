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

Put IFC files under `data/`, which git ignores.

## Tests

```bash
ruff check .
pytest
```

The tests build small IFC2X3 and IFC4 models in code, so they need no sample files.

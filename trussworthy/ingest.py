"""Parse IFC files into an `elements` table in SQLite."""

import argparse
import json
import sqlite3
from pathlib import Path

import ifcopenshell
import ifcopenshell.util.element as ue
import ifcopenshell.util.unit as uu

SCHEMA = """
CREATE TABLE IF NOT EXISTS elements (
    model_id TEXT NOT NULL,
    global_id TEXT NOT NULL,
    ifc_class TEXT NOT NULL,
    name TEXT,
    type_name TEXT,
    predefined_type TEXT,
    storey TEXT,
    storey_elevation_m REAL,
    materials TEXT,
    psets TEXT,  -- JSON; values stay in the model's own units
    PRIMARY KEY (model_id, global_id)
)
"""


def extract_elements(model: ifcopenshell.file) -> list[dict]:
    to_m = uu.calculate_unit_scale(model)
    rows = []
    for el in model.by_type("IfcElement"):
        # Openings, projections and virtual boundaries are not physical elements.
        if el.is_a("IfcFeatureElement") or el.is_a("IfcVirtualElement"):
            continue
        storey = ue.get_container(el, ifc_class="IfcBuildingStorey")
        el_type = ue.get_type(el)
        psets = {
            name: {k: v for k, v in props.items() if k != "id"}  # "id" is a file-internal step id
            for name, props in ue.get_psets(el).items()
        }
        rows.append({
            "global_id": el.GlobalId,
            "ifc_class": el.is_a(),
            "name": el.Name,
            "type_name": el_type.Name if el_type else None,
            "predefined_type": ue.get_predefined_type(el),
            "storey": storey.Name if storey else None,
            "storey_elevation_m": storey.Elevation * to_m if storey and storey.Elevation is not None else None,
            "materials": "; ".join(dict.fromkeys(m.Name for m in ue.get_materials(el) if m.Name)) or None,
            "psets": json.dumps(psets, default=str),
        })
    return rows


def ingest(ifc_path: Path, db_path: Path) -> int:
    # shortcut: model_id is the file stem, so two files with the same name overwrite each other; use a content hash if that bites.
    model_id = Path(ifc_path).stem
    rows = [{"model_id": model_id, **r} for r in extract_elements(ifcopenshell.open(str(ifc_path)))]
    con = sqlite3.connect(db_path)
    with con:
        con.execute(SCHEMA)
        con.execute("DELETE FROM elements WHERE model_id = ?", (model_id,))  # re-ingesting replaces the model
        con.executemany(
            "INSERT INTO elements VALUES (:model_id, :global_id, :ifc_class, :name, :type_name,"
            " :predefined_type, :storey, :storey_elevation_m, :materials, :psets)",
            rows,
        )
    con.close()
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ifc_files", nargs="+", type=Path)
    parser.add_argument("--db", type=Path, default=Path("data/elements.db"))
    args = parser.parse_args()
    args.db.parent.mkdir(parents=True, exist_ok=True)
    for path in args.ifc_files:
        print(f"{path.stem}: {ingest(path, args.db)} elements")


if __name__ == "__main__":
    main()

"""Parse IFC files into an `elements` table in SQLite."""

import argparse
import json
import multiprocessing
import sqlite3
from pathlib import Path

import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.element as ue
import ifcopenshell.util.shape as us
import ifcopenshell.util.unit as uu
import numpy as np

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
    length_m REAL,  -- longer side of the plan footprint
    width_m REAL,  -- shorter side of the plan footprint
    height_m REAL,
    z_min_m REAL,  -- lowest point, in world coordinates
    area_m2 REAL,  -- total surface area of the mesh
    mesh_vertices INTEGER,  -- detail level: furniture and fixtures have many, walls and slabs few
    n_openings INTEGER,  -- openings cut into this element (walls, slabs)
    fills_opening INTEGER,  -- 1 if it sits in an opening (doors, windows)
    n_connections INTEGER,  -- elements it is connected to (walls join walls)
    n_parts INTEGER,  -- parts it is assembled from (roofs, stairs, curtain walls)
    part_of_assembly INTEGER,  -- 1 if it is a part of another element (members, stair flights)
    overall_width_m REAL,  -- doors and windows: IFC OverallWidth, which includes the lining (frame)
    lining_thickness_m REAL,  -- doors and windows: lining thickness on each side, when the model gives it
    PRIMARY KEY (model_id, global_id)
)
"""
# No volume: many real meshes are open, and the mesh-volume formula gives garbage for them. Surface area is fine.
NO_GEOMETRY = dict.fromkeys(("length_m", "width_m", "height_m", "z_min_m", "area_m2", "mesh_vertices"))


def measure(model: ifcopenshell.file, elements: list) -> dict[str, dict]:
    """Body size of each element in meters, keyed by GlobalId. Elements without a body are left out."""
    sizes = {}
    if not elements:
        return sizes
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    settings.set("disable-opening-subtractions", True)  # openings barely change overall size but slow parsing a lot
    it = ifcopenshell.geom.iterator(settings, model, multiprocessing.cpu_count(), include=elements)
    if not it.initialize():  # False when none of the elements has geometry
        return sizes
    while True:
        shape = it.get()
        v = np.asarray(shape.geometry.verts).reshape(-1, 3)
        if len(v) >= 3:
            xy = v[:, :2] - v[:, :2].mean(axis=0)
            footprint = np.ptp(xy @ np.linalg.eigh(np.cov(xy.T))[1], axis=0)  # along the plan's principal axes, so rotation doesn't matter
            sizes[shape.guid] = {
                "length_m": footprint.max(),
                "width_m": footprint.min(),
                "height_m": np.ptp(v[:, 2]),
                "z_min_m": v[:, 2].min(),
                "area_m2": us.get_area(shape.geometry),
                "mesh_vertices": len(v),
            }
        if not it.next():
            return sizes


def extract_elements(model: ifcopenshell.file) -> list[dict]:
    to_m = uu.calculate_unit_scale(model)
    # Openings, projections and virtual boundaries are not physical elements.
    elements = [el for el in model.by_type("IfcElement") if not el.is_a("IfcFeatureElement") and not el.is_a("IfcVirtualElement")]
    sizes = measure(model, elements)
    rows = []
    for el in elements:
        storey = ue.get_container(el, ifc_class="IfcBuildingStorey")
        el_type = ue.get_type(el)
        psets = {
            name: {k: v for k, v in props.items() if k != "id"}  # "id" is a file-internal step id
            for name, props in ue.get_psets(el).items()
        }
        # IfcDoorLiningProperties / IfcWindowLiningProperties; exporters give them different names, so match the attribute.
        lining = next((v for p in psets.values() if isinstance(v := p.get("LiningThickness"), float)), None)
        width = getattr(el, "OverallWidth", None)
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
            **sizes.get(el.GlobalId, NO_GEOMETRY),
            "n_openings": len(el.HasOpenings),
            "fills_opening": int(bool(el.FillsVoids)),
            "n_connections": len(el.ConnectedTo) + len(el.ConnectedFrom),
            "n_parts": sum(len(rel.RelatedObjects) for rel in el.IsDecomposedBy),
            "part_of_assembly": int(bool(el.Decomposes)),
            "overall_width_m": width * to_m if width else None,
            "lining_thickness_m": lining * to_m if lining else None,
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
            " :predefined_type, :storey, :storey_elevation_m, :materials, :psets,"
            " :length_m, :width_m, :height_m, :z_min_m, :area_m2, :mesh_vertices,"
            " :n_openings, :fills_opening, :n_connections, :n_parts, :part_of_assembly, :overall_width_m, :lining_thickness_m)",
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

import json
import sqlite3

import ifcopenshell.api.aggregate
import ifcopenshell.api.context
import ifcopenshell.api.geometry
import ifcopenshell.api.material
import ifcopenshell.api.owner
import ifcopenshell.api.project
import ifcopenshell.api.pset
import ifcopenshell.api.root
import ifcopenshell.api.spatial
import ifcopenshell.api.type
import ifcopenshell.api.unit
import numpy as np
import pytest

from trussworthy.ingest import ingest


def build_model(schema: str):
    """Tiny model: a typed wall on Level 1, an uncontained proxy, and an opening that must be skipped."""
    f = ifcopenshell.api.project.create_file(version=schema)
    # IFC2X3 requires an owner history on every rooted entity, so it needs a user and an application first.
    org = ifcopenshell.api.owner.add_organisation(f)
    ifcopenshell.api.owner.add_person_and_organisation(f, person=ifcopenshell.api.owner.add_person(f), organisation=org)
    ifcopenshell.api.owner.add_application(f, application_developer=org)
    create = ifcopenshell.api.root.create_entity
    project = create(f, ifc_class="IfcProject", name="Test")
    mm = ifcopenshell.api.unit.add_si_unit(f, unit_type="LENGTHUNIT", prefix="MILLI")
    ifcopenshell.api.unit.assign_unit(f, units=[mm])
    site = create(f, ifc_class="IfcSite")
    building = create(f, ifc_class="IfcBuilding")
    storey = create(f, ifc_class="IfcBuildingStorey", name="Level 1")
    storey.Elevation = 3000.0
    ifcopenshell.api.aggregate.assign_object(f, products=[site], relating_object=project)
    ifcopenshell.api.aggregate.assign_object(f, products=[building], relating_object=site)
    ifcopenshell.api.aggregate.assign_object(f, products=[storey], relating_object=building)

    wall_type = create(f, ifc_class="IfcWallType", name="WT-200")
    concrete = ifcopenshell.api.material.add_material(f, name="Concrete")
    ifcopenshell.api.material.assign_material(f, products=[wall_type], type="IfcMaterial", material=concrete)
    pset = ifcopenshell.api.pset.add_pset(f, product=wall_type, name="Pset_WallCommon")
    ifcopenshell.api.pset.edit_pset(f, pset=pset, properties={"FireRating": "EI60"})

    wall = create(f, ifc_class="IfcWall", name="Wall 1")
    ifcopenshell.api.type.assign_type(f, related_objects=[wall], relating_type=wall_type)
    ifcopenshell.api.spatial.assign_container(f, products=[wall], relating_structure=storey)
    # 5 m x 0.2 m x 3 m body, rotated 30 degrees in plan and standing on the storey at z = 3 m.
    model_ctx = ifcopenshell.api.context.add_context(f, context_type="Model")
    body = ifcopenshell.api.context.add_context(f, context_type="Model", context_identifier="Body",
                                                target_view="MODEL_VIEW", parent=model_ctx)
    rep = ifcopenshell.api.geometry.add_wall_representation(f, context=body, length=5.0, height=3.0, thickness=0.2)
    ifcopenshell.api.geometry.assign_representation(f, product=wall, representation=rep)
    a = np.radians(30)
    placement = np.array([[np.cos(a), -np.sin(a), 0, 0], [np.sin(a), np.cos(a), 0, 0], [0, 0, 1, 3.0], [0, 0, 0, 1]])
    ifcopenshell.api.geometry.edit_object_placement(f, product=wall, matrix=placement)
    proxy = create(f, ifc_class="IfcBuildingElementProxy", name="Mystery box")
    create(f, ifc_class="IfcOpeningElement")
    return f, wall, proxy


@pytest.mark.parametrize("schema", ["IFC2X3", "IFC4"])
def test_ingest(tmp_path, schema):
    model, wall, proxy = build_model(schema)
    ifc_path, db_path = tmp_path / "house.ifc", tmp_path / "elements.db"
    model.write(str(ifc_path))

    assert ingest(ifc_path, db_path) == 2  # the opening is skipped
    assert ingest(ifc_path, db_path) == 2  # re-ingesting replaces rows instead of failing on the primary key

    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    rows = {r["global_id"]: r for r in con.execute("SELECT * FROM elements")}
    con.close()
    assert len(rows) == 2

    w = rows[wall.GlobalId]
    assert (w["model_id"], w["ifc_class"], w["name"], w["type_name"]) == ("house", "IfcWall", "Wall 1", "WT-200")
    assert (w["storey"], w["storey_elevation_m"]) == ("Level 1", 3.0)  # 3000 mm normalized to meters
    assert w["materials"] == "Concrete"  # inherited from the type
    assert json.loads(w["psets"])["Pset_WallCommon"]["FireRating"] == "EI60"
    size = [w[c] for c in ("length_m", "width_m", "height_m", "z_min_m")]
    assert size == pytest.approx([5.0, 0.2, 3.0, 3.0], abs=1e-6)  # the 30 degree rotation must not change the footprint

    p = rows[proxy.GlobalId]
    assert (p["ifc_class"], p["storey"], p["storey_elevation_m"], p["materials"], p["length_m"]) == (
        "IfcBuildingElementProxy", None, None, None, None)  # no body, so no size

"""URDF-derived geometric bounds; no claim of dynamic jump feasibility."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

REFERENCE_URDF = Path(__file__).resolve().parent / "reference/M20.urdf"


def model_geometry(path=REFERENCE_URDF):
    path = Path(path)
    root = ET.parse(path).getroot()
    joints = {node.attrib["name"]: node for node in root.findall("joint")}
    legs = {}
    for leg in ("fl", "fr", "hl", "hr"):
        def origin(suffix):
            return tuple(map(float, joints[f"{leg}_{suffix}_joint"].find("origin").attrib["xyz"].split()))
        upper = abs(origin("knee")[2])
        lower = abs(origin("wheel")[2])
        radius = float(root.find(f"link[@name='{leg}_wheel']/collision/geometry/cylinder").attrib["radius"])
        limits = {}
        for suffix in ("hipx", "hipy", "knee"):
            limit = joints[f"{leg}_{suffix}_joint"].find("limit").attrib
            limits[suffix] = {name: float(limit[name]) for name in ("lower", "upper", "effort", "velocity")}
        legs[leg] = {"hip_origin_m": origin("hipx"), "upper_m": upper, "lower_m": lower,
                     "wheel_radius_m": radius, "joint_limits": limits}
    reference = legs["fl"]
    reach = reference["upper_m"] + reference["lower_m"]
    radius = reference["wheel_radius_m"]
    nominal_height = (reference["upper_m"]*math.cos(0.6) + reference["lower_m"]*math.cos(0.4) + radius)
    return {"reference_urdf": str(path.name), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "official_model_commit": "119a332c544fe7cedc48d83754bbc20d8cddcf40",
            "hip_wheelbase_m": legs["fl"]["hip_origin_m"][0]-legs["hl"]["hip_origin_m"][0],
            "legs": legs, "straight_sagittal_hip_to_wheel_center_m": reach,
            "straight_sagittal_base_to_ground_m": reach + radius,
            "nominal_base_to_ground_m": nominal_height,
            "note": "Geometric bounds for hipx=0 and straight sagittal legs, excluding collision/torque/stability constraints."
            }


if __name__ == "__main__":
    print(json.dumps(model_geometry(), indent=2))

"""CV constructors for multi-component CVs (the CV ABI is one scalar per CV)."""
from ..spec.cv import CVSpec


def position_cv(name, entry, *, pbc=True, center="mass", components=("x", "y", "z")):
    """One scalar position CV per component: names <name>x, <name>y, <name>z (PLUMED POSITION; docs/
    cv_gyrate_position_secondary.md). entry: a single atom or a group (= CENTER/COM + POSITION)."""
    if not components:
        raise ValueError("position_cv needs at least one component")
    return [CVSpec(f"{name}{c}", "position", (entry,), pbc, {"component": c, "center": center})
            for c in components]

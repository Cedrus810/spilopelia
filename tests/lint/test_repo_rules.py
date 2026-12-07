"""Static checks for project rules that used to live only as prose (local project notes "项目约定", OpenMM_ES_Plan_v0.3 §4.3 / §6.1,
physics_contract §1.2). Pure stdlib AST scan of src/ (and examples/ for the /tmp rule): comments and docstrings are ignored,
nothing is imported, runs in well under a second. Doc audit 2026-12-07."""
import ast
import os

import pytest

pytestmark = [pytest.mark.cpu]

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PKG = os.path.join(ROOT, "src", "om_sampling")


def _py_files(*dirs):
    for d in dirs:
        for base, subdirs, files in os.walk(d):
            subdirs[:] = [s for s in subdirs if s != "__pycache__"]
            for f in sorted(files):
                if f.endswith(".py"):
                    yield os.path.join(base, f)


def _parse(path):
    with open(path, encoding="utf-8") as fh:
        return ast.parse(fh.read(), filename=path)


def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield node, a.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node, node.module


def _docstring_nodes(tree):
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                ids.add(id(body[0].value))
    return ids


def _rel(path):
    return os.path.relpath(path, ROOT)


def _report(hits):
    return "\n".join(hits)


def test_no_torch_compile():
    """CV/Bias code goes through TorchScript; acceleration is useCUDAGraphs, never torch.compile."""
    hits = []
    for p in _py_files(PKG):
        for node in ast.walk(_parse(p)):
            if isinstance(node, ast.Attribute) and _dotted(node) == "torch.compile":
                hits.append(f"{_rel(p)}:{node.lineno}")
    assert not hits, _report(hits)


def test_no_hashing_for_identity():
    """Identity, cache and resume use run_id / seq / monotonic versions, never hashes (v0.3 §6.1)."""
    hits = []
    for p in _py_files(PKG):
        tree = _parse(p)
        for node, mod in _imports(tree):
            if mod.split(".")[0] == "hashlib":
                hits.append(f"{_rel(p)}:{node.lineno} import {mod}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "hash":
                hits.append(f"{_rel(p)}:{node.lineno} hash()")
            if isinstance(node, ast.Attribute) and node.attr == "hexdigest":
                hits.append(f"{_rel(p)}:{node.lineno} .hexdigest")
    assert not hits, _report(hits)


def test_no_tmp_outputs():
    """Outputs go to experiments/<date>_<topic>/ or tests/_out, never /tmp."""
    hits = []
    for p in _py_files(PKG, os.path.join(ROOT, "examples")):
        tree = _parse(p)
        docs = _docstring_nodes(tree)
        for node, mod in _imports(tree):
            if mod.split(".")[0] == "tempfile":
                hits.append(f"{_rel(p)}:{node.lineno} import tempfile")
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs
                    and "/tmp" in node.value):
                hits.append(f"{_rel(p)}:{node.lineno} {node.value!r}")
    assert not hits, _report(hits)


_GRAPH_BREAKING_LINALG = {"eig", "eigh", "eigvals", "eigvalsh", "svd", "svdvals"}


def test_torchforce_modules_freeze_and_graph_safe():
    """backends/torch is scripted and frozen by openmm-torch: torch.jit.freeze strips .detach() (use torch.no_grad()),
    and host-synchronising linear algebra breaks CUDA-Graph capture (physics_contract §1.2). Inside forward(): no
    .item() and no print (host sync)."""
    hits = []
    for p in _py_files(os.path.join(PKG, "backends", "torch")):
        tree = _parse(p)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                if node.attr == "detach":
                    hits.append(f"{_rel(p)}:{node.lineno} .detach")
                d = _dotted(node)
                if d and d.startswith("torch.linalg.") and d.split(".")[-1] in _GRAPH_BREAKING_LINALG:
                    hits.append(f"{_rel(p)}:{node.lineno} {d}")
            if isinstance(node, ast.FunctionDef) and node.name == "forward":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute) and sub.attr == "item":
                        hits.append(f"{_rel(p)}:{sub.lineno} .item() in forward")
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "print":
                        hits.append(f"{_rel(p)}:{sub.lineno} print in forward")
    assert not hits, _report(hits)


def test_sidecar_and_transport_do_not_import_torch():
    """The Sidecar and transport layers stay torch-free (v0.3 §10; import torch alone costs minutes here)."""
    hits = []
    for sub in ("sidecar", "transport"):
        for p in _py_files(os.path.join(PKG, sub)):
            for node, mod in _imports(_parse(p)):
                if mod.split(".")[0] == "torch":
                    hits.append(f"{_rel(p)}:{node.lineno} import {mod}")
    assert not hits, _report(hits)


def test_no_pubsub_sockets():
    """Critical events go over request/reply sockets with seq numbers, never PUB/SUB (v0.3 §6.1)."""
    hits = []
    for p in _py_files(PKG):
        for node in ast.walk(_parse(p)):
            if isinstance(node, ast.Attribute) and _dotted(node) in {"zmq.PUB", "zmq.SUB", "zmq.XPUB", "zmq.XSUB"}:
                hits.append(f"{_rel(p)}:{node.lineno} {_dotted(node)}")
    assert not hits, _report(hits)


def test_no_placeholder_backends():
    """No empty JAX or PythonTorchForce scaffolding ahead of need (local project notes 项目约定)."""
    hits = []
    for p in _py_files(PKG):
        tree = _parse(p)
        for node, mod in _imports(tree):
            if mod.split(".")[0] == "jax":
                hits.append(f"{_rel(p)}:{node.lineno} import {mod}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == "PythonTorchForce":
                hits.append(f"{_rel(p)}:{node.lineno} PythonTorchForce")
            if isinstance(node, ast.Attribute) and node.attr == "PythonTorchForce":
                hits.append(f"{_rel(p)}:{node.lineno} PythonTorchForce")
    assert not hits, _report(hits)

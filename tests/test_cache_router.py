"""Index cache keyed by git blob hash; router thresholds (+ eval override)."""

import json

from tanukura_tensor.config import RouterCfg
from tanukura_tensor.index_cache import IndexCache, git_blob_hash
from tanukura_tensor.router import decide


def test_blob_hash_matches_git():
    assert git_blob_hash(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"
    assert git_blob_hash(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"


def test_cache_put_get_stale_prune(tmp_path):
    c = IndexCache(tmp_path / "s" / "i.sqlite", max_rows=2)
    files = {"a": b"1", "b": b"2", "c": b"3"}
    assert c.stale(files) == ["a", "b", "c"]
    for p, d in files.items():
        c.put(git_blob_hash(d), p, f"sum {p}", "m")
    assert c.count() == 2 and c.get(git_blob_hash(b"3")) == "sum c"
    assert c.stale({"a2": b"1"}) == ["a2"]  # oldest (a) was pruned


def test_router(tmp_path):
    cfg = RouterCfg(threshold_tokens=24000, cross_file_min_tokens=12000, cross_file_min_files=3)
    assert decide("fix typo", 500, 0, cfg, tmp_path).route == "direct-local"
    assert decide("x", 30000, 0, cfg, tmp_path).route == "cluster-pack"
    assert decide("refactor the drawer across modules", 500, 0, cfg, tmp_path, repo_tokens=50000).route == "cluster-pack"
    assert decide("refactor tiny", 500, 0, cfg, tmp_path, repo_tokens=100).route == "direct-local"
    assert decide("x", 99999, 0, cfg, tmp_path, cluster_ok=False).route == "direct-local"
    (tmp_path / "eval" / "results").mkdir(parents=True)
    (tmp_path / "eval" / "results" / "threshold.json").write_text(json.dumps({"threshold_tokens": 400}))
    r = decide("x", 500, 0, cfg, tmp_path)
    assert r.route == "cluster-pack" and "eval" in r.reason and r.threshold == 400

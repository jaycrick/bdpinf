"""Test the fit_knots profiling script on a small synthetic case."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

from bdpinf.inference import knots as knots_module

_METHODS = knots_module._THOROUGH_METHODS
_SWEEPS = knots_module._MAX_BRENT_SWEEPS
_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "profile_fit_knots.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("profile_fit_knots", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TestProfileFitKnots:
    """Test the profiling harness."""

    def test_synthetic_report(self, tmp_path: Path) -> None:
        script = _load_script()
        out = tmp_path / "p.json"
        case_path = tmp_path / "case.npz"
        script.main(
            [
                "--synthetic",
                "--kind",
                "pl",
                "--k",
                "1",
                "--max-sweeps",
                "1",
                "--no-bench",
                "--save-case",
                str(case_path),
                "--out",
                str(out),
            ]
        )
        report = json.loads(out.read_text())
        assert {"timing", "counts", "compile", "fits", "result"} <= set(report)
        assert report["timing"]["total_seconds"] > 0
        assert report["counts"]["inner_fits"] > 0
        assert report["counts"]["profile_calls"] > 0
        assert report["compile"]["count"] > 0
        assert all(f["seconds"] > 0 for f in report["fits"])
        assert knots_module._THOROUGH_METHODS == _METHODS
        assert knots_module._MAX_BRENT_SWEEPS == _SWEEPS
        assert knots_module._probe is None

        evaluated = tmp_path / "e.json"
        script.main(
            ["--case", str(case_path), "--evaluate-only", "--out", str(evaluated)]
        )
        assert "evaluate" in json.loads(evaluated.read_text())

    def test_bench_keys(self) -> None:
        script = _load_script()
        case = script.synthetic_case("pl", 1, 0)
        data = script.build_data(case)
        bench = script.bench_evaluation(data, case, np.array([50.0]), 1)
        assert set(bench) == set(script.KINDS)
        assert all(v["hessian_ms"] > 0 for v in bench.values())

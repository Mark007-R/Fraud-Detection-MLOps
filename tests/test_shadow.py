"""Shadow evaluator: shadow rows must be labelled with the production threshold."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.serving.shadow import ShadowConfig, ShadowEvaluator, _LoadedShadow
from src.telemetry import TelemetryConfig, TelemetryLogger


class _ConstModel:
    """Stand-in model that always scores 0.6."""

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.tile([0.4, 0.6], (len(X), 1))


def test_shadow_label_uses_production_threshold(tmp_path: Path) -> None:
    telemetry = TelemetryLogger(
        TelemetryConfig(database_url=f"sqlite:///{(tmp_path / 'tel.sqlite').as_posix()}")
    )
    evaluator = ShadowEvaluator(ShadowConfig(enabled=False), telemetry, feature_columns=["f0"])
    evaluator._handle = _LoadedShadow(model=_ConstModel(), version="2", source="test")
    try:
        fut = evaluator.fire(
            request_id="r1", features=pd.DataFrame([{"f0": 1.0}]), threshold=0.9
        )
        assert fut is not None
        assert fut.result(timeout=10)["probability"] == pytest.approx(0.6)
    finally:
        evaluator.shutdown()

    row = telemetry.recent_predictions(limit=1)[0]
    assert row["role"] == "shadow"
    assert row["threshold"] == pytest.approx(0.9)
    assert row["label"] == 0  # 0.6 < 0.9; the old hard-coded 0.5 gave 1

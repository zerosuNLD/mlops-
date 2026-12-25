import pandas as pd
import pytest

from data_pipeline.dataset_builder import FEATURE_COLUMNS, validate_training_frame, write_dataset


def _frame(rows=20):
    frame = pd.DataFrame({column: [0] * rows for column in FEATURE_COLUMNS})
    frame["Gender"] = ["Male"] * rows
    frame["CHURN"] = [0, 1] * (rows // 2)
    return frame


def test_write_dataset_creates_versioned_manifest(tmp_path):
    path, manifest = write_dataset(_frame(), output_root=tmp_path, dataset_id="test-v1")
    assert path.exists()
    assert manifest["dataset_id"] == "test-v1"
    assert manifest["row_count"] == 20
    assert (tmp_path / "test-v1" / "manifest.json").exists()


def test_validate_training_frame_rejects_single_class():
    frame = _frame()
    frame["CHURN"] = 0
    with pytest.raises(ValueError, match="both 0 and 1"):
        validate_training_frame(frame)

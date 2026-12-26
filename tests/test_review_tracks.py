"""Review files are independent snapshots of the validated, ordered observations."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ra3d import tracks
from ra3d.io import require_columns, require_integer, sha256, write_table


def sample():
    return pd.DataFrame(
        {
            "track_id": np.array([3, 3, 8], dtype=np.uint32),
            "frame": np.array([-7, 2, 1], dtype=np.int32),
            "x": np.array([9.0, 9.5, 9.1], dtype=np.float32),
            "y": [1.25, 2.0, 0.0],
            "z": [1.0, 1.0, 1.0],
            "diameter_px": [1.2, 3.0, 5.2],
            "vx": [np.nan, 0.3, np.nan],
        }
    )


def test_snapshot_skips_reencoding_and_survives_a_change_to_the_original(tmp_path, monkeypatch):
    path = tmp_path / "in.parquet"
    sample().to_parquet(path, index=False, compression="zstd", row_group_size=1)
    table, unchanged = tracks.read_track_input(path)
    assert unchanged == path
    digest = sha256(path)

    def unexpected(*args, **kwargs):
        pytest.fail("Unchanged numeric Parquet should not be re-encoded")

    monkeypatch.setattr(tracks, "write_table", unexpected)
    dest = tmp_path / "review" / "tracks.parquet"
    tracks.write_review_tracks(table, dest, unchanged=unchanged, input_sha256=digest)
    assert not path.samefile(dest)
    path.write_bytes(b"replaced")
    assert sha256(dest) == digest
    pd.testing.assert_frame_equal(pd.read_parquet(dest), sample(), check_exact=True)


def test_source_replaced_during_inference_does_not_publish_a_stale_copy(tmp_path):
    path = write_table(sample(), tmp_path / "in.parquet")
    table, unchanged = tracks.read_track_input(path)
    digest = sha256(path)
    write_table(sample().assign(x=0.0).astype({"x": "float32"}), path)
    dest = tmp_path / "review" / "tracks.parquet"
    with pytest.raises(ValueError, match="changed during inference"):
        tracks.write_review_tracks(table, dest, unchanged=unchanged, input_sha256=digest)
    assert not list(dest.parent.iterdir())


@pytest.mark.parametrize("case", ["sort", "alias", "index", "metadata", "snappy", "string"])
def test_normalization_and_metadata_fall_back_to_writing_the_validated_table(case, tmp_path, monkeypatch):
    path = tmp_path / "in.parquet"
    original = sample()
    if case == "sort":
        original = original.iloc[::-1]
    if case == "alias":
        original = original.rename(columns={"x": "xc", "y": "yc", "z": "slice"})
    if case == "index":
        original.index = pd.Index([0, 1, 2], name="source_index")
    if case == "string":
        original["extra"] = ["a", "b", "c"]
    arrow = pa.Table.from_pandas(original, preserve_index=case == "index")
    if case == "metadata":
        arrow = arrow.replace_schema_metadata({**arrow.schema.metadata, b"internal": b"omit"})
    pq.write_table(arrow, path, compression="snappy" if case == "snappy" else "zstd")
    table, unchanged = tracks.read_track_input(path)
    written = []

    def record(frame, destination):
        written.append(destination)
        return write_table(frame, destination)

    monkeypatch.setattr(tracks, "write_table", record)
    dest = tmp_path / "review" / "tracks.parquet"
    tracks.write_review_tracks(table, dest, unchanged=unchanged, input_sha256=sha256(path))
    assert written == [dest]
    expected = original if case == "string" else sample()
    pd.testing.assert_frame_equal(pd.read_parquet(dest), expected, check_exact=True)
    assert b"internal" not in pq.read_metadata(dest).metadata


def test_native_keys_and_nonfinite_values_still_checked_by_column():
    data = sample()
    require_integer(data, ["track_id", "frame"])
    require_columns(data, ["x", "diameter_px"], finite=True)
    with pytest.raises(ValueError, match="nonfinite"):
        require_columns(data, ["x", "vx"], finite=True)
    with pytest.raises(ValueError, match="nonfinite"):
        tracks._validate_tracks(data.assign(y=[1, 2, -np.inf]))
    with pytest.raises(ValueError, match="integers"):
        tracks._validate_tracks(data.assign(frame=[1, 2, 1.5]))
    with pytest.raises(ValueError, match="duplicate"):
        tracks._validate_tracks(data.assign(frame=[1, 1, 3]))


def test_nullable_and_text_input_keep_numeric_conversion():
    data = pd.DataFrame({"a": pd.array([1, 2], dtype="Int64"), "b": ["1", "2.0"]})
    require_integer(data, ["a", "b"])
    data.loc[0, "b"] = "2.1"
    with pytest.raises(ValueError, match="integers"):
        require_integer(data, ["b"])
    data.loc[1, "a"] = pd.NA
    with pytest.raises(ValueError, match="nonfinite"):
        require_integer(data, ["a"])
    with pytest.raises(ValueError):
        require_columns(data.assign(b=["", "invalid"]), ["b"], finite=True)

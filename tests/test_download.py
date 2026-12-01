from __future__ import annotations

from cxr.download import download_file

NEVER_REQUESTED = "http://invalid.invalid/never-requested"  # any request to this URL would fail


def test_complete_part_file_is_renamed_without_downloading(tmp_path):
    """Interrupted after the last chunk but before the rename: finish without asking for bytes past the end."""
    dest = tmp_path / "images_001.tar.gz"
    (tmp_path / "images_001.tar.gz.part").write_bytes(b"x" * 10)
    download_file(NEVER_REQUESTED, dest, expected_size=10, retries=1)
    assert dest.read_bytes() == b"x" * 10
    assert not (tmp_path / "images_001.tar.gz.part").exists()


def test_finished_file_is_skipped(tmp_path):
    dest = tmp_path / "test_list.txt"
    dest.write_bytes(b"y" * 5)
    download_file(NEVER_REQUESTED, dest, expected_size=5, retries=1)
    assert dest.read_bytes() == b"y" * 5

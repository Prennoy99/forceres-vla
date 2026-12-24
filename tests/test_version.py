from forceres.version import code_version


def test_stamp_file_is_used(tmp_path):
    (tmp_path / "CODE_VERSION").write_text("abc123-dirty\n")
    assert code_version(tmp_path) == "abc123-dirty"


def test_no_stamp_and_no_git_is_unknown(tmp_path):
    assert code_version(tmp_path) == "unknown"

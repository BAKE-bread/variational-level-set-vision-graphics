from scripts.verify_environment import _versions_match


def test_environment_version_matching_is_exact_except_conda_opencv() -> None:
    assert _versions_match("numpy", "2.3.1", "2.3.1")
    assert _versions_match("torch", "2.5.1", "2.5.1+cu124")
    assert _versions_match(
        "opencv-python-headless",
        "4.13.0.92",
        "4.13.0",
    )
    assert not _versions_match("numpy", "2.3.1", "2.3.2")

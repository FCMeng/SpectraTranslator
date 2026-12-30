from pathlib import Path

import pytest

from spectra_translator.assets import assert_neutral_output_tree
from spectra_translator.provenance import assert_publication_neutral_path


@pytest.mark.parametrize("term", ["qme14s_all", "review", "revision"])
def test_forbidden_output_terms(term):
    with pytest.raises(ValueError):
        assert_publication_neutral_path(Path("outputs") / term / "table.csv")


def test_neutral_tree_passes(tmp_path):
    (tmp_path / "publication_assets").mkdir()
    assert_neutral_output_tree(tmp_path)

import pytest

from spectra_translator.data.smiles import SmilesTokenizer


def test_common_token_vocabulary_size_is_padded_without_changing_special_ids():
    tokenizer = SmilesTokenizer.fit(["CCO", "CCN"], max_length=16, vocabulary_size=256)
    assert tokenizer.vocab_size == 256
    assert tokenizer.token_to_id["<pad>"] == 0
    assert tokenizer.token_to_id["<unk>"] == 1
    assert tokenizer.token_to_id["<cls>"] == 2


def test_formula_tokens_include_hydrogen_and_no_connectivity_symbols():
    pytest.importorskip("rdkit")
    from spectra_translator.data.smiles import FormulaTokenizer, tokenize_formula

    assert tokenize_formula("CCO") == ["element:C", "count:2", "element:H", "count:6", "element:O", "count:1"]
    tokenizer = FormulaTokenizer.fit(["CCO", "COC"], max_length=16, vocabulary_size=256)
    left, left_mask = tokenizer.encode("CCO")
    right, right_mask = tokenizer.encode("COC")
    assert (left == right).all()
    assert (left_mask == right_mask).all()

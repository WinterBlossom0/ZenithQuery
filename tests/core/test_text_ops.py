"""Tests for text_ops utilities."""

import pytest

from src.diagnostic_rag.core.text_ops import split_sentences, tokenize_words, unique_normalized


class TestSplitSentences:
    def test_single_sentence(self):
        assert split_sentences("The patient has a fever.") == ["The patient has a fever."]

    def test_multiple_sentences(self):
        result = split_sentences("Fever started Monday. Pain worsened today.")
        assert result == ["Fever started Monday.", "Pain worsened today."]

    def test_exclamation_mark(self):
        result = split_sentences("Emergency!")
        assert result == ["Emergency!"]

    def test_question_mark(self):
        result = split_sentences("Are you feeling ill?")
        assert result == ["Are you feeling ill?"]

    def test_mixed_endings(self):
        result = split_sentences("Hi. How are you? Great!")
        assert result == ["Hi.", "How are you?", "Great!"]

    def test_empty_string(self):
        assert split_sentences("") == []

    def test_no_punctuation(self):
        assert split_sentences("hello world") == ["hello world"]

    def test_trailing_text_without_punctuation(self):
        result = split_sentences("First sentence. Second sentence no period")
        assert result == ["First sentence.", "Second sentence no period"]

    def test_multiple_periods(self):
        result = split_sentences("Dr. Smith arrived. Patient stable.")
        assert result == ["Dr.", "Smith arrived.", "Patient stable."]

    def test_whitespace_handling(self):
        result = split_sentences("  Sentence one.   Sentence two.  ")
        assert result == ["Sentence one.", "Sentence two."]


class TestTokenizeWords:
    def test_basic_sentence(self):
        result = tokenize_words("Hello world test")
        assert result == ["hello", "world", "test"]

    def test_punctuation_stripped(self):
        result = tokenize_words("Hello, world!")
        assert result == ["hello", "world"]

    def test_hyphenated_words(self):
        result = tokenize_words("self-correcting re-test")
        assert result == ["self-correcting", "re-test"]

    def test_numbers_included(self):
        result = tokenize_words("Patient is 45 years old")
        assert result == ["patient", "is", "45", "years", "old"]

    def test_min_len_filter(self):
        result = tokenize_words("a be the", min_len=2)
        assert result == ["be", "the"]

    def test_empty_string(self):
        assert tokenize_words("") == []

    def test_mixed_case_normalized(self):
        result = tokenize_words("HELLO World")
        assert result == ["hello", "world"]

    def test_special_chars_removed(self):
        result = tokenize_words("price: $100 @home")
        assert result == ["price", "100", "home"]

    def test_leading_trailing_hyphens_stripped(self):
        result = tokenize_words("-test- hello- -world")
        assert result == ["test", "hello", "world"]


class TestUniqueNormalized:
    def test_deduplicates(self):
        result = unique_normalized(["Apple", "apple", "APPLE"])
        assert result == ["apple"]

    def test_preserves_order(self):
        result = unique_normalized(["banana", "Apple", "cherry", "banana"])
        assert result == ["banana", "apple", "cherry"]

    def test_strips_whitespace(self):
        result = unique_normalized(["  hello  ", "hello", "hello "])
        assert result == ["hello"]

    def test_empty_items_skipped(self):
        result = unique_normalized(["a", "", "  ", "b"])
        assert result == ["a", "b"]

    def test_generator_input(self):
        result = unique_normalized(x for x in ["a", "a", "b"])
        assert result == ["a", "b"]

    def test_empty_input(self):
        assert unique_normalized([]) == []

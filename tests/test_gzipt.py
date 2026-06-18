import unittest

import gzipt


class CorpusWindowTests(unittest.TestCase):
    def test_select_corpus_window_prefers_prompt_match_beyond_initial_window(self):
        corpus = (b"xyz " * 1200) + b"Question: color? Answer: cerulean\n"
        recent = b"Question: color? Answer:"

        window = gzipt.select_corpus_window(corpus, recent, window=80, lookahead=8)

        self.assertIn(b"Answer: cerulean", window)

    def test_select_corpus_window_respects_deflate_history_budget(self):
        corpus = b"a" * 100
        recent = b"b" * gzipt.GZIP_WINDOW

        self.assertEqual(gzipt.select_corpus_window(corpus, recent, window=80), b"")

    def test_generation_uses_matched_late_corpus_continuation(self):
        corpus = (b"xyz " * 1200) + b"Question: color? Answer: cerulean\n"
        prompt = b"Question: color? Answer:"
        expected = b" cerulean"

        out = gzipt.generate(
            corpus,
            prompt,
            len(expected),
            window=80,
            horizon=3,
            beam_width=8,
            temperature=0,
            tail=64,
            workers=1,
        )

        self.assertEqual(out, expected)

    def test_build_successors_maps_kgrams_to_following_bytes(self):
        successors = gzipt.build_successors(b"abcdX abcdY abcdX", 4)

        self.assertEqual(successors[b"abcd"], (ord("X"), ord("Y")))

    def test_step_alphabet_filters_successors_through_custom_alphabet(self):
        successors = {b"abcd": (ord("X"), ord("Y"))}
        full = (ord("Y"), ord("Z"))

        alphabet = gzipt.step_alphabet(
            b"--abcd",
            successors,
            4,
            full,
            frozenset(full),
            min_size=0,
        )

        self.assertEqual(alphabet, (ord("Y"),))

    def test_step_alphabet_falls_back_when_custom_alphabet_filters_all(self):
        successors = {b"abcd": (ord("X"),)}
        full = (ord("Y"), ord("Z"))

        alphabet = gzipt.step_alphabet(
            b"--abcd",
            successors,
            4,
            full,
            frozenset(full),
            min_size=0,
        )

        self.assertEqual(alphabet, full)

    def test_step_alphabet_falls_back_when_pruned_set_is_too_small(self):
        successors = {b"abcd": (ord("X"),)}
        full = (ord("X"), ord("Y"))

        alphabet = gzipt.step_alphabet(
            b"--abcd",
            successors,
            4,
            full,
            frozenset(full),
            min_size=2,
        )

        self.assertEqual(alphabet, full)


if __name__ == "__main__":
    unittest.main()

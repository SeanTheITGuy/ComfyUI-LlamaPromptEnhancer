import unittest

from llama_prompt_enhancer import clean_prompt


class PromptCleanupTests(unittest.TestCase):
    def test_empty_thought_channel(self):
        self.assertEqual(clean_prompt("<|channel>thought\n<channel|>Dawn"), "Dawn")

    def test_multiple_blocks_and_end_marker(self):
        content = (
            "  <|channel>thought\nfirst\nsecond<channel|>\n"
            "<think>more notes</think>\n Dawn\nover water <|im_end|>next turn"
        )
        self.assertEqual(clean_prompt(content), "Dawn\nover water")

    def test_preserve_prompt_text(self):
        for prompt in (
            "<Picture 1> shows a sign reading <think>hello</think>",
            "<|channel>thought\nunfinished",
            "<|channel>other\ntext<channel|>",
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(clean_prompt(prompt), prompt)

"""Regression: Deep's LocalAI template must frame messages before the bridge."""

import os
import unittest
from pathlib import Path


class DeepTemplateTest(unittest.TestCase):
    def test_chatml_frames_tools_and_history_at_correct_template_levels(self):
        path = Path(os.environ.get("DEEP_YAML_PATH", "Qwen3.8-Flash-Next-Deep.yaml"))
        source = path.read_text(encoding="utf-8")
        self.assertRegex(source, r"(?m)^name: Qwen3\.8-Flash-Next-Deep$")
        self.assertRegex(source, r"(?m)^backend: strata-deep$")
        self.assertRegex(source, r"(?m)^  use_tokenizer_template: false$")
        self.assertRegex(source, r'(?m)^  join_chat_messages_by_character: ""$')
        self.assertRegex(source, r"(?m)^  chat_message: \|$")
        self.assertRegex(source, r"(?m)^  chat: \|$")
        message = source.split("\n  chat_message: |\n", 1)[1].split("\n  chat: |\n", 1)[0]
        chat = source.split("\n  chat: |\n", 1)[1]
        self.assertIn("{{ .Input }}", chat)
        self.assertNotIn(".messages", chat)
        self.assertTrue(chat.rstrip().endswith("<|im_start|>assistant"))
        for marker in (".RoleName", ".Content", "<|im_end|>",
                       "<tool_response>", "<bridge_tool_history>"):
            with self.subTest(marker=marker):
                self.assertIn(marker, message)


if __name__ == "__main__":
    unittest.main()

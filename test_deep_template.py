"""Deep must hand role-separated chat messages to its gRPC backend."""

import os
import unittest
from pathlib import Path


class DeepTemplateTest(unittest.TestCase):
    def test_chat_uses_structured_messages_not_flat_template(self):
        path = Path(os.environ.get("DEEP_YAML_PATH", "Qwen3.8-Flash-Next-Deep.yaml"))
        source = path.read_text(encoding="utf-8")
        self.assertRegex(source, r"(?m)^name: Qwen3\.8-Flash-Next-Deep$")
        self.assertRegex(source, r"(?m)^backend: strata-deep$")
        self.assertRegex(source, r"(?m)^  use_tokenizer_template: true$")
        self.assertNotIn("  chat_message:", source)
        self.assertNotIn("  chat:", source)
        self.assertNotIn("<bridge_literal_b64>", source)


if __name__ == "__main__":
    unittest.main()

"""Request fields of the wrong shape are a ValueError (a 400 naming the field), not an AttributeError/TypeError (a 500)."""
import unittest

from serve.frontend import anthropic_to_messages, openai_to_messages

HI = [{"role": "user", "content": "hi"}]


class ChatShapes(unittest.TestCase):
    def test_chat_template_kwargs_not_object(self):
        for bad in ([1], "x", 3):
            with self.assertRaisesRegex(ValueError, "chat_template_kwargs"):
                openai_to_messages({"messages": HI, "chat_template_kwargs": bad})

    def test_role_not_string(self):
        with self.assertRaisesRegex(ValueError, r"messages\[0\]\.role"):
            openai_to_messages({"messages": [{"role": 5, "content": "hi"}]})

    def test_content_not_string_or_list(self):
        with self.assertRaisesRegex(ValueError, r"messages\[0\]\.content"):
            openai_to_messages({"messages": [{"role": "user", "content": 3}]})

    def test_valid_unchanged(self):
        openai_to_messages({"messages": HI, "chat_template_kwargs": {"enable_thinking": False}})
        openai_to_messages({"messages": HI, "chat_template_kwargs": None})


class AnthropicShapes(unittest.TestCase):
    def test_role_not_string(self):
        with self.assertRaisesRegex(ValueError, r"messages\[0\]\.role"):
            anthropic_to_messages({"messages": [{"role": 5, "content": "hi"}]})

    def test_content_not_string_or_list(self):
        with self.assertRaisesRegex(ValueError, r"messages\[0\]\.content"):
            anthropic_to_messages({"messages": [{"role": "user", "content": 3}]})

    def test_block_not_object(self):
        for bad in (["x"], [3], [{"type": "text", "text": "a"}, None]):
            with self.assertRaisesRegex(ValueError, r"messages\[0\]\.content"):
                anthropic_to_messages({"messages": [{"role": "user", "content": bad}]})

    def test_unknown_block_type_still_left_out(self):
        anthropic_to_messages({"messages": [{"role": "user", "content": [{"type": "text", "text": "a"},
                                                                         {"type": "document"}]}]})


if __name__ == "__main__":
    unittest.main()

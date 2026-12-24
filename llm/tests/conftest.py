import pytest


class FakeLLM:
    """Plays back scripted replies, so tests need no model server."""

    model = "fake-llm"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, tools=None, max_tokens=300, temperature=0.0):
        self.calls.append(messages)
        content = self.replies.pop(0) if self.replies else "OK"
        if isinstance(content, dict):          # a tool call
            message = {"role": "assistant", "content": "", "tool_calls": [content]}
        else:
            message = {"role": "assistant", "content": content}
        return {"choices": [{"message": message}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}}


@pytest.fixture
def fake_llm():
    return FakeLLM

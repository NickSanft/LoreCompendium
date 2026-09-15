"""
Tests for conversation.py

Covers pure helper functions (format_prompt, get_source_info,
get_system_description) and the ask_stuff entry point with a mocked LangGraph
app so no Ollama connection is needed.
"""
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestGetSourceInfo(unittest.TestCase):
    def test_discord_text_mentions_discord_and_user(self):
        from conversation import get_source_info
        from lore_utils import MessageSource
        result = get_source_info(MessageSource.DISCORD_TEXT, "user123")
        self.assertIn("Discord", result)
        self.assertIn("user123", result)

    def test_discord_voice_includes_word_limit(self):
        from conversation import get_source_info
        from lore_utils import MessageSource
        result = get_source_info(MessageSource.DISCORD_VOICE, "user123")
        self.assertIn("30 words", result)

    def test_local_source_mentions_cli(self):
        from conversation import get_source_info
        from lore_utils import MessageSource
        result = get_source_info(MessageSource.LOCAL, "user123")
        self.assertIn("CLI", result)


class TestFormatPrompt(unittest.TestCase):
    def test_includes_prompt_and_user_id(self):
        from conversation import format_prompt
        from lore_utils import MessageSource
        result = format_prompt("What is lore?", MessageSource.DISCORD_TEXT, "alice")
        self.assertIn("What is lore?", result)
        self.assertIn("alice", result)

    def test_prompt_is_a_string(self):
        from conversation import format_prompt
        from lore_utils import MessageSource
        result = format_prompt("hello", MessageSource.LOCAL, "bob")
        self.assertIsInstance(result, str)


class TestGetSystemDescription(unittest.TestCase):
    def test_contains_system_description_constant(self):
        from conversation import get_system_description
        from lore_utils import SYSTEM_DESCRIPTION
        result = get_system_description()
        self.assertIn(SYSTEM_DESCRIPTION, result)

    def test_mentions_search_documents_tool(self):
        from conversation import get_system_description
        result = get_system_description()
        self.assertIn("search_documents", result)


class TestAskStuff(unittest.TestCase):
    def _make_stream_output(self, content="Test response"):
        mock_msg = MagicMock()
        mock_msg.content = content
        return [{"messages": [mock_msg]}]

    def test_returns_string_response(self):
        import conversation
        from lore_utils import MessageSource
        stream_output = self._make_stream_output("Hello there!")
        with patch.object(conversation.app, "stream", return_value=iter(stream_output)):
            result = conversation.ask_stuff("What is lore?", "user1", MessageSource.DISCORD_TEXT)
        self.assertEqual(result, "Hello there!")

    def test_special_chars_in_user_id_do_not_crash(self):
        """User IDs with special characters should not crash ask_stuff."""
        import conversation
        from lore_utils import MessageSource
        stream_output = self._make_stream_output("Response")
        with patch.object(conversation.app, "stream", return_value=iter(stream_output)):
            result = conversation.ask_stuff("q", "user@#$%123", MessageSource.DISCORD_TEXT)
        self.assertIsInstance(result, str)

    def test_returns_empty_string_when_stream_yields_nothing(self):
        import conversation
        from lore_utils import MessageSource
        with patch.object(conversation.app, "stream", return_value=iter([])):
            result = conversation.ask_stuff("q", "user1", MessageSource.DISCORD_TEXT)
        self.assertEqual(result, "")

    def _captured_config(self, user_id, **kwargs):
        import conversation
        from lore_utils import MessageSource
        stream_output = self._make_stream_output("Response")
        captured = {}

        def capturing_stream(inputs, config, **_):
            captured["config"] = config
            captured["inputs"] = inputs
            return iter(stream_output)

        with patch.object(conversation.app, "stream", side_effect=capturing_stream):
            conversation.ask_stuff("q", user_id, MessageSource.DISCORD_TEXT, **kwargs)
        return captured

    def test_passes_user_id_verbatim_as_thread_id(self):
        captured = self._captured_config("user!@#123")
        self.assertEqual(captured["config"]["configurable"]["thread_id"], "user!@#123")

    def test_ids_differing_only_in_punctuation_get_separate_threads(self):
        """Regression: stripping to alphanumerics merged "a.b" and "ab" into one memory."""
        first = self._captured_config("a.b")["config"]["configurable"]["thread_id"]
        second = self._captured_config("ab")["config"]["configurable"]["thread_id"]
        self.assertNotEqual(first, second)

    def test_display_name_is_shown_to_the_model_not_the_id(self):
        captured = self._captured_config("123456789012345678", display_name="nicksanft")
        prompt = captured["inputs"]["messages"][0][1]
        self.assertIn("nicksanft", prompt)
        self.assertNotIn("123456789012345678", prompt)
        self.assertEqual(captured["config"]["configurable"]["thread_id"], "123456789012345678")

    def test_display_name_defaults_to_user_id(self):
        captured = self._captured_config("alice")
        self.assertIn("alice", captured["inputs"]["messages"][0][1])


class TestConversationMemory(unittest.TestCase):
    """Exercise the real compiled graph and MemorySaver checkpointer.

    Only the inner ReAct agent is mocked, so the message reducer and the
    checkpoint are the real ones. That matters: the reply-typing bug lived in
    how MessagesState coerces a node's return value, which a mock of the outer
    graph cannot see.
    """

    def setUp(self):
        import uuid
        self.run_id = uuid.uuid4().hex  # keep threads isolated from other tests

    def _ask(self, user_id, prompt, reply):
        import conversation
        from langchain_core.messages import AIMessage
        from lore_utils import MessageSource

        def fake_agent_stream(inputs, config=None, stream_mode=None):
            yield {"messages": list(inputs["messages"]) + [AIMessage(content=reply)]}

        with patch.object(conversation.conversation_react_agent, "stream", side_effect=fake_agent_stream):
            return conversation.ask_stuff(prompt, user_id, MessageSource.DISCORD_TEXT)

    def _thread(self, user_id):
        import conversation
        state = conversation.app.get_state({"configurable": {"thread_id": user_id}})
        return state.values.get("messages", [])

    def test_reply_is_checkpointed_as_an_ai_message(self):
        from langchain_core.messages import AIMessage, HumanMessage
        user = f"u-{self.run_id}"
        self._ask(user, "Who is Dagbert?", "Dagbert is a cat.")
        messages = self._thread(user)
        self.assertEqual([type(m) for m in messages], [HumanMessage, AIMessage])
        self.assertEqual(messages[1].content, "Dagbert is a cat.")

    def test_turns_alternate_human_and_ai(self):
        from langchain_core.messages import AIMessage, HumanMessage
        user = f"u-{self.run_id}"
        self._ask(user, "Who is Dagbert?", "Dagbert is a cat.")
        self._ask(user, "What colour is she?", "Tortoiseshell.")
        self.assertEqual(
            [type(m) for m in self._thread(user)],
            [HumanMessage, AIMessage, HumanMessage, AIMessage],
        )

    def test_model_sees_its_previous_reply_as_an_assistant_turn(self):
        import conversation
        from langchain_core.messages import AIMessage
        from lore_utils import MessageSource
        user = f"u-{self.run_id}"
        self._ask(user, "Who is Dagbert?", "Dagbert is a cat.")

        received = {}

        def capturing_agent_stream(inputs, config=None, stream_mode=None):
            received["messages"] = list(inputs["messages"])
            yield {"messages": list(inputs["messages"]) + [AIMessage(content="Tortoiseshell.")]}

        with patch.object(conversation.conversation_react_agent, "stream", side_effect=capturing_agent_stream):
            conversation.ask_stuff("What colour is she?", user, MessageSource.DISCORD_TEXT)

        prior = [m for m in received["messages"] if getattr(m, "content", None) == "Dagbert is a cat."]
        self.assertEqual(len(prior), 1)
        self.assertIsInstance(prior[0], AIMessage)

    def test_users_differing_only_in_punctuation_do_not_share_memory(self):
        self._ask(f"a.b-{self.run_id}", "I am the first user", "Hello first")
        self._ask(f"ab-{self.run_id}", "I am the second user", "Hello second")
        self.assertEqual(len(self._thread(f"a.b-{self.run_id}")), 2)
        self.assertEqual(len(self._thread(f"ab-{self.run_id}")), 2)


class TestHistoryTrimming(unittest.TestCase):
    def test_history_trimmed_to_max(self):
        """conversation() should trim history to MAX_HISTORY_MESSAGES before passing to the agent."""
        import conversation
        from unittest.mock import MagicMock, patch

        captured_inputs = {}

        def fake_stream(inputs, config=None, stream_mode=None):
            captured_inputs.update(inputs)
            mock_msg = MagicMock()
            mock_msg.content = "reply"
            mock_msg.tool_calls = []
            return iter([{"messages": [mock_msg]}])

        # Build a state with more messages than the limit
        over_limit = conversation.MAX_HISTORY_MESSAGES + 10
        fake_messages = [MagicMock() for _ in range(over_limit)]
        for m in fake_messages:
            m.content = "msg"
            m.tool_calls = []

        state = {"messages": fake_messages}
        config = {"metadata": {"user_id": "u1", "thread_id": "u1"}}

        with patch.object(conversation.conversation_react_agent, "stream", side_effect=fake_stream):
            conversation.conversation(state, config)

        passed_messages = captured_inputs.get("messages", [])
        # Subtract 1 for the system message prepended inside conversation()
        history_passed = [m for m in passed_messages if not (isinstance(m, tuple) and m[0] == "system")]
        self.assertLessEqual(len(history_passed), conversation.MAX_HISTORY_MESSAGES)

    def test_short_history_not_trimmed(self):
        """If history is under the limit, all messages should be passed through."""
        import conversation
        from unittest.mock import MagicMock, patch

        captured_inputs = {}

        def fake_stream(inputs, config=None, stream_mode=None):
            captured_inputs.update(inputs)
            mock_msg = MagicMock()
            mock_msg.content = "reply"
            mock_msg.tool_calls = []
            return iter([{"messages": [mock_msg]}])

        short_history = [MagicMock() for _ in range(5)]
        for m in short_history:
            m.content = "msg"
            m.tool_calls = []

        state = {"messages": short_history}
        config = {"metadata": {"user_id": "u1", "thread_id": "u1"}}

        with patch.object(conversation.conversation_react_agent, "stream", side_effect=fake_stream):
            conversation.conversation(state, config)

        passed_messages = captured_inputs.get("messages", [])
        history_passed = [m for m in passed_messages if not (isinstance(m, tuple) and m[0] == "system")]
        self.assertEqual(len(history_passed), 5)


if __name__ == "__main__":
    unittest.main()

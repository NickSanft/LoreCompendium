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


class TestOverlappingTurns(unittest.TestCase):
    """One conversational turn per user at a time, with per-request streaming.

    A reply can take longer than Discord's rate-limit window, so a user can send
    a second message while the first is still generating. Overlapping turns on
    one memory thread each load the same checkpoint and write back separately:
    whichever finishes last wins, and the other reply vanishes from memory.

    Concurrency is coordinated with threading.Event rather than sleeps, so the
    ordering is deterministic.
    """

    def setUp(self):
        import uuid
        self.run_id = uuid.uuid4().hex

    def _blocking_agent(self, started, release, reply="first reply"):
        from langchain_core.messages import AIMessage, AIMessageChunk

        def agent_stream(inputs, config=None, stream_mode=None):
            started.set()
            release.wait(timeout=5)
            if stream_mode == "messages":
                yield (AIMessageChunk(content=reply), {})
            else:
                yield {"messages": list(inputs["messages"]) + [AIMessage(content=reply)]}
        return agent_stream

    def _start_blocked_turn(self, user, stream_queue=None):
        """Start a turn for *user* in a thread and return once it holds the turn."""
        import threading
        import conversation
        from lore_utils import MessageSource
        started, release = threading.Event(), threading.Event()
        patcher = patch.object(conversation.conversation_react_agent, "stream",
                               side_effect=self._blocking_agent(started, release))
        patcher.start()
        self.addCleanup(patcher.stop)
        result = {}

        def run():
            result["reply"] = conversation.ask_stuff("first question", user, MessageSource.DISCORD_TEXT, stream_queue)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self.assertTrue(started.wait(timeout=5), "first turn never reached the model")
        return release, thread, result

    def _drain(self, q):
        items = []
        while True:
            item = q.get(timeout=5)
            if item is None:
                return items
            items.append(item)

    def test_overlapping_turn_for_the_same_user_is_refused(self):
        import conversation
        from lore_utils import MessageSource
        user = f"u-{self.run_id}"
        release, thread, _ = self._start_blocked_turn(user)
        try:
            with self.assertRaises(conversation.ConversationInProgressError):
                conversation.ask_stuff("second question", user, MessageSource.DISCORD_TEXT)
        finally:
            release.set()
            thread.join(timeout=5)

    def test_refused_turn_still_closes_its_stream(self):
        import queue
        import conversation
        from lore_utils import MessageSource
        user = f"u-{self.run_id}"
        release, thread, _ = self._start_blocked_turn(user)
        second_q = queue.Queue()
        try:
            with self.assertRaises(conversation.ConversationInProgressError):
                conversation.ask_stuff("second question", user, MessageSource.DISCORD_TEXT, second_q)
            self.assertEqual(self._drain(second_q), [])  # sentinel arrives, nothing else
        finally:
            release.set()
            thread.join(timeout=5)

    def test_refused_overlap_does_not_drop_the_first_reply_from_memory(self):
        from langchain_core.messages import AIMessage, HumanMessage
        import conversation
        from lore_utils import MessageSource
        user = f"u-{self.run_id}"
        release, thread, result = self._start_blocked_turn(user)
        with self.assertRaises(conversation.ConversationInProgressError):
            conversation.ask_stuff("second question", user, MessageSource.DISCORD_TEXT)
        release.set()
        thread.join(timeout=5)
        self.assertEqual(result["reply"], "first reply")

        def second_agent(inputs, config=None, stream_mode=None):
            yield {"messages": list(inputs["messages"]) + [AIMessage(content="second reply")]}

        with patch.object(conversation.conversation_react_agent, "stream", side_effect=second_agent):
            conversation.ask_stuff("second question, resent", user, MessageSource.DISCORD_TEXT)

        messages = conversation.app.get_state({"configurable": {"thread_id": user}}).values["messages"]
        self.assertEqual([type(m) for m in messages], [HumanMessage, AIMessage, HumanMessage, AIMessage])
        self.assertEqual([m.content for m in messages if isinstance(m, AIMessage)], ["first reply", "second reply"])

    def test_different_users_are_not_serialised_against_each_other(self):
        import conversation
        from langchain_core.messages import AIMessage
        from lore_utils import MessageSource
        release, thread, _ = self._start_blocked_turn(f"busy-{self.run_id}")
        try:
            def other_agent(inputs, config=None, stream_mode=None):
                yield {"messages": list(inputs["messages"]) + [AIMessage(content="other reply")]}

            with patch.object(conversation.conversation_react_agent, "stream", side_effect=other_agent):
                reply = conversation.ask_stuff("hello", f"other-{self.run_id}", MessageSource.DISCORD_TEXT)
            self.assertEqual(reply, "other reply")
        finally:
            release.set()
            thread.join(timeout=5)

    def test_turn_is_released_after_a_failure(self):
        import conversation
        from langchain_core.messages import AIMessage
        from lore_utils import MessageSource
        user = f"u-{self.run_id}"
        with patch.object(conversation.conversation_react_agent, "stream", side_effect=RuntimeError("ollama down")):
            with self.assertRaises(RuntimeError):
                conversation.ask_stuff("q", user, MessageSource.DISCORD_TEXT)

        def ok_agent(inputs, config=None, stream_mode=None):
            yield {"messages": list(inputs["messages"]) + [AIMessage(content="recovered")]}

        with patch.object(conversation.conversation_react_agent, "stream", side_effect=ok_agent):
            self.assertEqual(conversation.ask_stuff("q", user, MessageSource.DISCORD_TEXT), "recovered")

    def test_stream_queue_travels_with_its_own_request(self):
        import queue
        user = f"u-{self.run_id}"
        own_q = queue.Queue()
        release, thread, _ = self._start_blocked_turn(user, stream_queue=own_q)
        release.set()
        thread.join(timeout=5)
        self.assertEqual("".join(self._drain(own_q)), "first reply")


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

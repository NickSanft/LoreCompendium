"""
Tests for discord_main.py

Covers pure utility functions (split_into_chunks, _validate_query,
_check_rate_limit), plus the conversational branch of on_message, which is
called directly with a mocked message since the handlers otherwise need a live
bot connection.
"""
import asyncio
import os
import sys
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestSplitIntoChunks(unittest.TestCase):
    def _split(self, text, size=2000):
        from discord_main import split_into_chunks
        return split_into_chunks(text, size)

    def test_short_string_returns_single_chunk(self):
        result = self._split("hello world")
        self.assertEqual(result, ["hello world"])

    def test_exactly_chunk_size_returns_single_chunk(self):
        text = "x" * 2000
        result = self._split(text)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0], text)

    def test_one_over_chunk_size_returns_two_chunks(self):
        text = "x" * 2001
        result = self._split(text)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0], "x" * 2000)
        self.assertEqual(result[1], "x")

    def test_chunks_cover_full_content(self):
        text = "ab" * 3000
        result = self._split(text)
        self.assertEqual("".join(result), text)

    def test_all_chunks_within_size_limit(self):
        text = "z" * 9999
        result = self._split(text)
        for chunk in result:
            self.assertLessEqual(len(chunk), 2000)

    def test_empty_string_returns_empty_list(self):
        result = self._split("")
        self.assertEqual(result, [])

    def test_custom_chunk_size(self):
        text = "a" * 10
        result = self._split(text, size=3)
        self.assertEqual(len(result), 4)
        self.assertEqual(result[0], "aaa")
        self.assertEqual(result[-1], "a")

    # --- Boundary-aware behaviour ---

    def test_prefers_newline_boundary_over_hard_cut(self):
        # Newline is at or past the halfway mark — should split there
        text = "hello\nworld and more text here"
        result = self._split(text, size=10)
        # No chunk may exceed the size limit
        self.assertFalse(any(len(c) > 10 for c in result))
        # The word "hello" must not be split across chunks
        joined = " ".join(result)
        self.assertIn("hello", joined)

    def test_prefers_double_newline_over_single(self):
        # Double newline past the halfway mark should be chosen over single newline
        text = "paragraph one\n\nparagraph two extra words here"
        result = self._split(text, size=20)
        self.assertFalse(any(len(c) > 20 for c in result))
        # "paragraph one" should be intact in some chunk
        self.assertTrue(any("paragraph one" in c for c in result))

    def test_falls_back_to_sentence_boundary(self):
        # No newlines, but a sentence end past the halfway mark of the window
        text = "First sentence. " + "x" * 20
        result = self._split(text, size=25)
        self.assertFalse(any(len(c) > 25 for c in result))
        # "First sentence" should be intact in the first chunk
        self.assertTrue(any("First sentence" in c for c in result))

    def test_content_preserved_with_boundary_splitting(self):
        text = "Line one.\nLine two.\nLine three.\nLine four.\nLine five."
        result = self._split(text, size=30)
        # All chunks within limit
        self.assertFalse(any(len(c) > 30 for c in result))
        # Every line's content should appear in some chunk
        for line in ["Line one", "Line two", "Line three", "Line four", "Line five"]:
            self.assertTrue(any(line in c for c in result), f"'{line}' missing from chunks")


class TestValidateQuery(unittest.TestCase):
    def test_valid_query_returns_none(self):
        from discord_main import _validate_query
        self.assertIsNone(_validate_query("What happened at the Battle of Helm's Deep?"))

    def test_empty_string_is_invalid(self):
        from discord_main import _validate_query
        self.assertIsNotNone(_validate_query(""))

    def test_whitespace_only_is_invalid(self):
        from discord_main import _validate_query
        self.assertIsNotNone(_validate_query("   "))

    def test_query_at_max_length_is_valid(self):
        from discord_main import _validate_query, _MAX_QUERY_LENGTH
        self.assertIsNone(_validate_query("a" * _MAX_QUERY_LENGTH))

    def test_query_over_max_length_is_invalid(self):
        from discord_main import _validate_query, _MAX_QUERY_LENGTH
        result = _validate_query("a" * (_MAX_QUERY_LENGTH + 1))
        self.assertIsNotNone(result)
        self.assertIn(str(_MAX_QUERY_LENGTH), result)


class TestFmtSize(unittest.TestCase):
    def test_bytes(self):
        from discord_main import _fmt_size
        self.assertEqual(_fmt_size(0), "0 B")
        self.assertEqual(_fmt_size(512), "512 B")

    def test_kilobytes(self):
        from discord_main import _fmt_size
        self.assertIn("KB", _fmt_size(2048))

    def test_megabytes(self):
        from discord_main import _fmt_size
        self.assertIn("MB", _fmt_size(2 * 1024 * 1024))

    def test_gigabytes(self):
        from discord_main import _fmt_size
        self.assertIn("GB", _fmt_size(2 * 1024 ** 3))


class TestStreamToInteraction(unittest.IsolatedAsyncioTestCase):
    async def test_edits_with_cursor_then_final_edit(self):
        import queue as q_module
        from discord_main import _stream_to_interaction

        interaction = MagicMock()
        interaction.edit_original_response = AsyncMock()

        sq = q_module.Queue()
        sq.put("Hello ")
        sq.put("world")
        sq.put(None)  # sentinel

        task = asyncio.ensure_future(asyncio.sleep(0))
        await task

        await _stream_to_interaction(interaction, sq, task)
        interaction.edit_original_response.assert_called()

    async def test_exits_cleanly_when_task_done_and_queue_empty(self):
        import queue as q_module
        from discord_main import _stream_to_interaction

        interaction = MagicMock()
        interaction.edit_original_response = AsyncMock()

        sq = q_module.Queue()  # empty queue, no sentinel
        task = asyncio.ensure_future(asyncio.sleep(0))
        await task  # mark done

        # Should return without hanging
        await asyncio.wait_for(_stream_to_interaction(interaction, sq, task), timeout=2.0)


class TestClassifyError(unittest.TestCase):
    def test_connection_error_mentions_ollama(self):
        from discord_main import _classify_error
        result = _classify_error(ConnectionRefusedError("connection refused"))
        self.assertIn("Ollama", result)

    def test_timeout_error_mentions_ollama(self):
        from discord_main import _classify_error
        result = _classify_error(TimeoutError("timeout"))
        self.assertIn("Ollama", result)

    def test_generic_error_gives_fallback_message(self):
        from discord_main import _classify_error
        result = _classify_error(RuntimeError("something else entirely"))
        self.assertIsInstance(result, str)
        self.assertGreater(len(result), 0)

    def test_connection_string_in_message_triggers_ollama_hint(self):
        from discord_main import _classify_error
        result = _classify_error(RuntimeError("cannot reach connection endpoint"))
        self.assertIn("Ollama", result)


class TestCheckRateLimit(unittest.TestCase):
    def setUp(self):
        import discord_main
        # Reset the dict before each test to avoid cross-test pollution
        discord_main._user_last_query.clear()

    def test_first_request_is_allowed(self):
        from discord_main import _check_rate_limit
        self.assertEqual(_check_rate_limit("user1"), 0.0)

    def test_immediate_second_request_is_blocked(self):
        from discord_main import _check_rate_limit
        _check_rate_limit("user1")
        remaining = _check_rate_limit("user1")
        self.assertGreater(remaining, 0)

    def test_different_users_are_independent(self):
        from discord_main import _check_rate_limit
        _check_rate_limit("user1")
        # user2 has never queried — should be allowed
        self.assertEqual(_check_rate_limit("user2"), 0.0)

    def test_request_allowed_after_cooldown(self):
        import discord_main
        from discord_main import _check_rate_limit, _RATE_LIMIT_SECONDS
        # Manually set the last query time to well in the past
        past = time.time() - (_RATE_LIMIT_SECONDS + 1)
        discord_main._user_last_query["user1"] = past
        self.assertEqual(_check_rate_limit("user1"), 0.0)

    def test_blocked_returns_positive_remaining_time(self):
        from discord_main import _check_rate_limit
        _check_rate_limit("user1")
        remaining = _check_rate_limit("user1")
        self.assertGreater(remaining, 0)
        self.assertLessEqual(remaining, 10)


class TestOnMessageConversationIdentity(unittest.IsolatedAsyncioTestCase):
    """Conversational replies must be keyed on the Discord account ID.

    The username was once used as the memory key, and conversation.py stripped
    it to alphanumerics, so distinct users could share one memory.
    """

    async def _run_dm(self, author_id, author_name):
        from unittest.mock import PropertyMock
        import discord
        import discord_main

        discord_main._user_last_query.clear()
        message = MagicMock()
        message.attachments = []
        message.author.id = author_id
        message.author.name = author_name
        message.clean_content = "Who is Dagbert?"
        message.channel = MagicMock(spec=discord.DMChannel)
        message.channel.send = AsyncMock(return_value=MagicMock())

        bot_user = MagicMock()
        bot_user.mentioned_in.return_value = False

        with patch.object(type(discord_main.client), "user", new_callable=PropertyMock, return_value=bot_user), \
                patch.object(discord_main, "ask_stuff", return_value="answer") as mock_ask, \
                patch.object(discord_main, "_stream_to_message", new=AsyncMock()), \
                patch.object(discord_main, "chunk_and_send", new=AsyncMock()):
            await discord_main.on_message(message)
        return mock_ask

    async def test_memory_key_is_the_account_id(self):
        mock_ask = await self._run_dm(123456789012345678, "nicksanft")
        mock_ask.assert_called_once()
        self.assertEqual(mock_ask.call_args.args[1], "123456789012345678")

    async def test_username_is_passed_only_as_the_display_name(self):
        mock_ask = await self._run_dm(123456789012345678, "nicksanft")
        self.assertEqual(mock_ask.call_args.args[4], "nicksanft")

    async def test_accounts_sharing_a_username_get_distinct_keys(self):
        # Legacy discriminator accounts (name#1234, name#5678) share .name.
        first = await self._run_dm(111, "nick")
        second = await self._run_dm(222, "nick")
        self.assertNotEqual(first.call_args.args[1], second.call_args.args[1])


class TestOnMessageOverlappingTurns(unittest.IsolatedAsyncioTestCase):
    """A user must not start a second conversational turn while one is generating.

    Replies routinely outlast the 10-second rate limit, so the cooldown alone
    does not prevent overlap.
    """

    def setUp(self):
        import discord_main
        discord_main._user_last_query.clear()
        discord_main._conversations_in_progress.clear()
        self.addCleanup(discord_main._conversations_in_progress.clear)

    def _dm(self, author_id=123456789012345678, content="Who is Dagbert?"):
        import discord
        message = MagicMock()
        message.attachments = []
        message.author.id = author_id
        message.author.name = "nicksanft"
        message.clean_content = content
        message.channel = MagicMock(spec=discord.DMChannel)
        message.channel.send = AsyncMock(return_value=MagicMock())
        return message

    def _patches(self, ask_stuff):
        from contextlib import ExitStack
        from unittest.mock import PropertyMock
        import discord_main
        bot_user = MagicMock()
        bot_user.mentioned_in.return_value = False
        stack = ExitStack()
        stack.enter_context(patch.object(type(discord_main.client), "user",
                                         new_callable=PropertyMock, return_value=bot_user))
        stack.enter_context(patch.object(discord_main, "ask_stuff", side_effect=ask_stuff))
        stack.enter_context(patch.object(discord_main, "_stream_to_message", new=AsyncMock()))
        chunk_and_send = stack.enter_context(patch.object(discord_main, "chunk_and_send", new=AsyncMock()))
        return stack, chunk_and_send

    def _sent_texts(self, message):
        return [c.args[0] for c in message.channel.send.call_args_list if c.args]

    async def test_second_message_during_a_reply_is_refused(self):
        import threading
        import discord_main
        started, release = threading.Event(), threading.Event()
        calls = []

        def blocking_ask(*args):
            calls.append(args)
            started.set()
            release.wait(timeout=5)
            return "first answer"

        stack, _ = self._patches(blocking_ask)
        with stack:
            first_msg, second_msg = self._dm(content="first"), self._dm(content="second")
            first = asyncio.create_task(discord_main.on_message(first_msg))
            self.assertTrue(await asyncio.to_thread(started.wait, 5), "first reply never started")

            await discord_main.on_message(second_msg)

            release.set()
            await asyncio.wait_for(first, timeout=5)

        self.assertEqual(len(calls), 1, "the overlapping message must not reach the model")
        self.assertIn(discord_main._CONVERSATION_BUSY_MESSAGE, self._sent_texts(second_msg))
        self.assertNotIn("▌", self._sent_texts(second_msg), "no placeholder should be posted for a refusal")

    async def test_refusal_does_not_spend_the_cooldown(self):
        import discord_main
        user_key = "123456789012345678"
        discord_main._conversations_in_progress.add(user_key)
        discord_main._user_last_query[user_key] = 1000.0
        stack, _ = self._patches(lambda *a: "unused")
        with stack:
            await discord_main.on_message(self._dm())
        self.assertEqual(discord_main._user_last_query[user_key], 1000.0)

    async def test_user_can_message_again_once_the_reply_is_sent(self):
        import discord_main
        stack, _ = self._patches(lambda *a: "answer")
        with stack:
            await discord_main.on_message(self._dm())
            self.assertNotIn("123456789012345678", discord_main._conversations_in_progress)

    async def test_in_progress_flag_is_cleared_when_the_reply_fails(self):
        import discord_main

        def failing_ask(*args):
            raise RuntimeError("model crashed")

        stack, _ = self._patches(failing_ask)
        with stack:
            await discord_main.on_message(self._dm())
        self.assertNotIn("123456789012345678", discord_main._conversations_in_progress)

    async def test_engine_refusal_is_shown_as_the_busy_message(self):
        import discord_main
        from conversation import ConversationInProgressError

        def refusing_ask(*args):
            raise ConversationInProgressError(args[1])

        stack, chunk_and_send = self._patches(refusing_ask)
        with stack:
            await discord_main.on_message(self._dm())
        self.assertEqual(chunk_and_send.call_args.args[2], discord_main._CONVERSATION_BUSY_MESSAGE)

    async def test_other_users_are_not_blocked(self):
        import discord_main
        discord_main._conversations_in_progress.add("111")
        calls = []
        stack, _ = self._patches(lambda *a: calls.append(a) or "answer")
        with stack:
            await discord_main.on_message(self._dm(author_id=222))
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()

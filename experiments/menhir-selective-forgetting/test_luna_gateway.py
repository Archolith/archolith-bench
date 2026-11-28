"""Offline checks with injected upstreams. No OpenAI credentials or network required."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cth_flex.errors import FlexHTTPError

from luna_gateway import CHAT, CHAT_PATH, EMBEDDING, EMBEDDING_PATH, Gateway


CHAT_BODY = {
    "model": CHAT,
    "messages": [{"role": "user", "content": "What is retained?"}],
    "max_tokens": 1000,
}
EMBED_BODY = {"model": EMBEDDING, "input": ["Marlow", "loading"]}


class GatewayTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "spend.json"
        self.chat_calls = []
        self.embed_calls = []

    def chat(self, request):
        self.chat_calls.append(request)
        return {
            "service_tier": "flex",
            "usage": {"prompt_tokens": 100, "completion_tokens": 20,
                      "prompt_tokens_details": {"cached_tokens": 40}},
            "choices": [],
        }

    def embed(self, request):
        self.embed_calls.append(request)
        return {"data": [], "usage": {"prompt_tokens": 10, "total_tokens": 10}}

    def gateway(self, chat=None):
        return Gateway(self.path, chat or self.chat, self.embed)

    def test_real_rates_settle_both_routes_in_one_durable_ledger(self):
        gateway = self.gateway()
        self.assertEqual(gateway.send(CHAT_PATH, CHAT_BODY)[0], 200)
        self.assertEqual(gateway.send(EMBEDDING_PATH, EMBED_BODY)[0], 200)
        self.assertEqual(self.chat_calls[0]["service_tier"], "flex")
        self.assertEqual(self.chat_calls[0]["max_completion_tokens"], 1000)
        self.assertNotIn("max_tokens", self.chat_calls[0])
        self.assertEqual(self.embed_calls, [EMBED_BODY])
        stats = self.gateway().ledger.summary()
        self.assertAlmostEqual(stats["spent_usd"], (60 * .05 + 40 * .005 + 20 * .25 + 10 * .02) / 1e6)
        self.assertEqual(stats["reserved_usd"], 0)

    def test_duplicate_key_is_never_sent_twice_across_concurrency_and_restart(self):
        gateway = self.gateway()
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: gateway.send(CHAT_PATH, CHAT_BODY, "once"), range(8)))
        self.assertEqual(sorted(status for status, _ in results), [200] + [409] * 7)
        self.assertEqual(self.gateway().send(EMBEDDING_PATH, EMBED_BODY, "once")[0], 409)
        self.assertEqual(len(self.chat_calls), 1)
        self.assertEqual(self.embed_calls, [])

    def test_budget_ceiling_applies_after_restart(self):
        ledger = self.gateway().ledger
        with ledger._locked() as data:
            data[ledger.day()] = {"paid": {"state": "returned", "cost": .999999}}
            ledger._save(data)
        gateway = self.gateway()
        self.assertEqual(gateway.send(CHAT_PATH, CHAT_BODY)[0], 429)
        self.assertEqual(gateway.send(EMBEDDING_PATH, EMBED_BODY)[0], 429)
        self.assertEqual(self.chat_calls + self.embed_calls, [])

    def test_quota_and_auth_halt_both_routes_and_redact_provider_details(self):
        for status, code, expected in (
            (429, "insufficient_quota", "upstream_quota"),
            (401, "invalid_api_key", "upstream_auth"),
        ):
            with self.subTest(status=status):
                self.path = self.path.with_name(f"spend-{status}.json")

                def rejected(_request):
                    raise FlexHTTPError(status, body={"error": {"code": code, "message": "PRIVATE"}})

                result = self.gateway(rejected).send(CHAT_PATH, CHAT_BODY)
                self.assertEqual(result[1]["error"]["code"], expected)
                self.assertNotIn("PRIVATE", str(result) + self.path.read_text())
                self.assertEqual(self.gateway().send(EMBEDDING_PATH, EMBED_BODY)[0], 503)
        self.assertEqual(self.embed_calls, [])

    def test_unconfirmed_dispatch_keeps_hold(self):
        def timed_out(_request):
            raise TimeoutError("PRIVATE")

        result = self.gateway(timed_out).send(CHAT_PATH, CHAT_BODY)
        self.assertEqual(result[0], 502)
        self.assertNotIn("PRIVATE", str(result))
        stats = self.gateway().ledger.summary()
        self.assertEqual(stats["spent_usd"], 0)
        self.assertGreater(stats["reserved_usd"], 0)
        self.assertEqual(self.gateway().send(CHAT_PATH, CHAT_BODY)[0], 503)
        self.assertEqual(self.chat_calls, [])

    def test_non_flex_reply_charged_at_conservative_rates_and_run_halted(self):
        def returned_default(request):
            return {**self.chat(request), "service_tier": "default"}

        gateway = self.gateway(returned_default)
        result = gateway.send(CHAT_PATH, CHAT_BODY)
        self.assertEqual(result[1]["error"]["code"], "unexpected_service_tier")
        self.assertAlmostEqual(gateway.ledger.summary()["spent_usd"], (60 * .10 + 40 * .01 + 20 * .50) / 1e6)
        self.assertEqual(gateway.send(CHAT_PATH, CHAT_BODY)[0], 503)
        self.assertEqual(len(self.chat_calls), 1)

    def test_rejects_alternate_model_tier_stream_and_media(self):
        gateway = self.gateway()
        for edit in (
            {"model": "different-model"}, {"service_tier": "default"}, {"stream": True},
            {"n": True}, {"max_tokens": True}, {"extra_body": {"service_tier": "auto"}},
            {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
        ):
            self.assertEqual(gateway.send(CHAT_PATH, {**CHAT_BODY, **edit})[0], 400)
        self.assertEqual(self.chat_calls, [])


if __name__ == "__main__":
    unittest.main()

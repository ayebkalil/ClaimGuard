"""Offline checks for the policy chatbot. No index or API key needed."""
import unittest
from unittest.mock import Mock, patch

from langchain_core.runnables import RunnableLambda

from src.policy_chat import ALL, ask_policy_question, company_filter


class PolicyChatTests(unittest.TestCase):
    def setUp(self):
        self.search = Mock(return_value={"context_text": "[Source #1] 15 days", "citations": [{"rank": 1}]})
        retriever = Mock()
        retriever.get_retriever.return_value.search_with_citations = self.search
        self.model = Mock(return_value="15 days [1]")
        modules = patch.dict("sys.modules", {
            "src.retriever": retriever,
            "src.generation": Mock(llm=RunnableLambda(lambda prompt: self.model(prompt.to_string()))),
        })
        modules.start()
        self.addCleanup(modules.stop)

    def test_company_scope(self):
        self.assertIsNone(company_filter(ALL))
        self.assertEqual(company_filter("Google").must[0].match.value, "Google")
        files = company_filter("Best Buy").must[0].match.any
        self.assertIn("bestbuy_return_and_exchange_policy.pdf", files)
        self.assertTrue(all(name.startswith("bestbuy_") for name in files))

    def test_follow_up_stays_in_scope(self):
        history = [{"role": "user", "content": "Return window?", "company": "Best Buy", "generate": True}]
        ask_policy_question("And for members?", history, "Best Buy")
        self.assertIn("Return window?", self.search.call_args.args[0])
        ask_policy_question("And for members?", history, "NovaRetail")
        self.assertNotIn("Return window?", self.model.call_args.args[0])

    def test_local_question_stays_local(self):
        ask_policy_question("Local question", [], ALL, generate=False)
        self.model.assert_not_called()
        history = [{"role": "user", "content": "Local question", "company": ALL, "generate": False}]
        ask_policy_question("And for members?", history, ALL)
        self.assertNotIn("Local question", self.model.call_args.args[0])

    def test_empty_results_and_bad_reference(self):
        self.model.return_value = "Unsupported answer [5]"
        reply = ask_policy_question("Return window?", [], ALL)
        self.assertNotIn("Unsupported answer", reply["content"])
        self.assertEqual(reply["sources"], [{"rank": 1}])
        self.search.return_value = {"citations": []}
        self.assertEqual(ask_policy_question("Anything?", [], ALL)["sources"], [])
        self.model.assert_called_once()

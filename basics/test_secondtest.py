from dotenv import load_dotenv
load_dotenv()

from deepeval.test_case import LLMTestCase
from deepeval import evaluate
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.models import AnthropicModel

test_case = LLMTestCase(
    name="Test Case 1",
    input="What is the capital of France?",
    actual_output="the capital of France is India",
    expected_output="Paris"
)

evaluate([test_case], metrics=[AnswerRelevancyMetric(model=AnthropicModel(model="claude-sonnet-4-6"))])

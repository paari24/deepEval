from deepeval.test_case import LLMTestCase
from deepeval import evaluate
from deepeval.metrics import ExactMatchMetric

test_case = LLMTestCase(
    name="Test Case 1",
    input="What is the capital of France?",
    actual_output="Paris",
    expected_output="Paris"
)

evaluate([test_case], metrics=[ExactMatchMetric()])

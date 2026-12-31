# Classifier model switch: gpt-4 → gpt-6-luna — plan

`gpt-4` now returns 404 model_not_found. Smallest change in `OpenAIClassifier.classify`
(Chat Completions, openai SDK 2.14.0, which already supports both parameters):

- `model="gpt-6-luna"`, add `reasoning_effort="none"`.
- `max_tokens=5` → `max_completion_tokens=5` (counts reasoning tokens too; none with effort "none").
- Keep `temperature=0`: Luna accepts sampling parameters only with effort "none", which this sets.
- Prompt, messages and output parsing unchanged.

Test first (`tests/test_llm_classifier.py`): a fake client records the create() kwargs; assert the
exact parameter set, no `max_tokens`, messages unchanged, and the label parsing still works.
No real client and no network. Then the full offline suite, then one real baseline run.

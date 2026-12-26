"""Score two generated sentences with alternative references for the first sentence."""

from permetrics import TextGenerationMetric

# Each outer entry is one sentence. Either reference is acceptable for the first generated sentence.
metric = TextGenerationMetric(
    [["a red bird", "one red bird"], ["a blue fish"]],
    ["a red bird", "a small fish"],
)

# The second output replaces blue with small. It shares two words but no adjacent word pair with its reference.
# That explains the second ROUGE-2 score of zero. WER and CER count errors, so smaller is better.
print(metric.get_metrics_by_list_names(["BLEU", "ROUGE1", "ROUGEL", "CHRF", "WER", "CER"]))
print("ROUGE-2 by sentence", metric.ROUGE2(multi_output="raw_values"))
print(metric.get_metrics_by_dict({"BLEU": {"smooth": "none"}, "D1": {}, "EM": {}}))

"""Score two generated sentences with alternative references for the first sentence."""

from permetrics import TextGenerationMetric


metric = TextGenerationMetric(
    [["a red bird", "one red bird"], ["a blue fish"]],
    ["a red bird", "a small fish"],
)
print(metric.get_metrics_by_list_names(["BLEU", "ROUGE1", "ROUGEL", "CHRF", "WER", "CER"]))
print(metric.ROUGE2(multi_output="raw_values"))
print(metric.get_metrics_by_dict({"BLEU": {"smooth": "none"}, "D1": {}, "EM": {}}))

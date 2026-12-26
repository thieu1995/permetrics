"""Keep a supplied tokenizer's boundaries and compare word order."""

from permetrics import TextGenerationMetric


metric = TextGenerationMetric(
    [["red", "bird"], ["a", "small", "fish"]],
    [["bird", "red"], ["a", "small", "fish"]],
    tokenized=True,
)
print(metric.ROUGE1(multi_output="raw_values"))
print(metric.ROUGEL(multi_output="raw_values"))
print(metric.WER(), metric.D2())

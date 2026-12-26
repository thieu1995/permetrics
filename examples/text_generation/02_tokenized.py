"""Keep a supplied tokenizer's boundaries and compare word order."""

from permetrics import TextGenerationMetric

# Each inner list contains tokens from one sentence. tokenized=True preserves the supplied word boundaries.
metric = TextGenerationMetric(
    [["red", "bird"], ["a", "small", "fish"]],
    [["bird", "red"], ["a", "small", "fish"]],
    tokenized=True,
)

# The first output reverses two words. ROUGE-1 gives full credit, while ROUGE-L can match only one in sequence.
# The second sentence is an exact match and scores 1 on both measures.
print("ROUGE-1 by sentence", metric.ROUGE1(multi_output="raw_values"))
print("ROUGE-L by sentence", metric.ROUGEL(multi_output="raw_values"))
print("Word error rate and distinct bigram ratio", metric.WER(), metric.D2())

Text Generation Metrics
=======================

Use ``TextGenerationMetric`` for string and token comparisons. The evaluator
does not load a model, vocabulary or language-specific tokenizer. BLEU and chrF
are fractions on [0, 1]. Multiply by 100 for comparisons with percentage reports.

Sentences and alternatives
---------------------------

Pass two strings for a single example or aligned lists of sentences for a batch.
For multiple references use an outer list of examples and an inner list of
alternatives, even for one example. With ``tokenized=True`` replace each sentence
with a list of nonempty tokens without whitespace. Otherwise tokenization splits
on whitespace, keeping punctuation. Case is preserved unless ``lowercase=True``.
The empty string is a valid sentence.

Pooling counts
--------------

* BLEU clips each n-gram count against the maximum across references and pools
  counts over examples :cite:`papineni2002bleu`. Here :math:`p_n` is modified
  precision and :math:`c,r` are total hypothesis and closest-reference lengths
  in tokens, with shorter references winning ties. The default uses up to four
  orders, omits unavailable orders and smooths successive zero matches with
  pseudo-counts 1/2, 1/4 and so on. No unigram match gives zero. Set
  ``smooth="none", effective_order=False`` for unsmoothed fixed-order BLEU.
* ROUGE compares n-gram multisets or longest common subsequences
  :cite:`lin2004rouge`. For count :math:`H_g` in a hypothesis and :math:`R_g`
  in a reference, use the smaller count as overlap. Select the best reference
  for each requested ``measure`` (``"f1"``, ``"precision"`` or ``"recall"``).
  EM and ROUGE average across examples or support ``multi_output="raw_values"``.
* chrF uses character orders one to six and beta two :cite:`popovic2015chrf`.
  It selects the best reference per example and pools counts before averaging
  precision and recall over available orders. Spaces are removed unless
  ``whitespace=True``. Orders missing in a reference skip hypothesis counts.
* WER and CER use unit-cost Levenshtein edits. Select the fewest edits, then
  the shortest reference per example. CER rejoins tokens with single spaces.
  When the total reference length is zero, return the insertion count.
  LR returns one for two empty corpora and infinity for generated text alone.
* Distinct measures use the multiset :math:`H_n` of generated token n-grams.
  They only need ``y_pred``. Empty n-gram overlaps and diversity scores give zero.

Worked example
--------------

Score two generated sentences with alternative references for the first sentence.

.. code-block:: python

    from permetrics import TextGenerationMetric

    metric = TextGenerationMetric(
        [["a red bird", "one red bird"], ["a blue fish"]],
        ["a red bird", "a small fish"],
    )
    print(round(metric.BLEU(), 5))  # 0.59282
    print(round(metric.ROUGE1(), 5))  # 0.83333
    print(round(metric.ROUGEL(), 5))  # 0.83333
    print(round(metric.CHRF(), 5))  # 0.57757

Metric reference
----------------

Use ``TextGenerationMetric.get_support("all", verbose=False)`` for ranges and names.

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`BLEU <text_generation/BLEU>`
     - Corpus BLEU
     - Higher is better
   * - :doc:`BP <text_generation/BP>`
     - Brevity penalty
     - Descriptive
   * - :doc:`ROUGE1 <text_generation/ROUGE1>`
     - ROUGE-1
     - Higher is better
   * - :doc:`ROUGE2 <text_generation/ROUGE2>`
     - ROUGE-2
     - Higher is better
   * - :doc:`ROUGEN <text_generation/ROUGEN>`
     - ROUGE-N
     - Higher is better
   * - :doc:`ROUGEL <text_generation/ROUGEL>`
     - ROUGE-L
     - Higher is better
   * - :doc:`CHRF <text_generation/CHRF>`
     - Character n-gram F-score
     - Higher is better
   * - :doc:`WER <text_generation/WER>`
     - Word error rate
     - Lower is better
   * - :doc:`CER <text_generation/CER>`
     - Character error rate
     - Lower is better
   * - :doc:`EM <text_generation/EM>`
     - Exact match
     - Higher is better
   * - :doc:`D1 <text_generation/D1>`
     - Distinct-1
     - Higher is better
   * - :doc:`D2 <text_generation/D2>`
     - Distinct-2
     - Higher is better
   * - :doc:`DN <text_generation/DN>`
     - Distinct-n
     - Higher is better
   * - :doc:`LR <text_generation/LR>`
     - Length ratio
     - Closest to one

.. toctree::
   :hidden:

   text_generation/BLEU
   text_generation/BP
   text_generation/ROUGE1
   text_generation/ROUGE2
   text_generation/ROUGEN
   text_generation/ROUGEL
   text_generation/CHRF
   text_generation/WER
   text_generation/CER
   text_generation/EM
   text_generation/D1
   text_generation/D2
   text_generation/DN
   text_generation/LR

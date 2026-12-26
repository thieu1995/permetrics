#!/usr/bin/env python
# Created by "Thieu" at 11:35, 25/03/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

# Store six binary decisions once. Two mistakes give Hamming loss 2/6.
# Three of the four true negatives are identified correctly, giving specificity 0.75.
from permetrics.classification import ClassificationMetric

y_true = [0, 1, 0, 0, 1, 0]
y_pred = [0, 1, 0, 0, 0, 1]

evaluator = ClassificationMetric(y_true, y_pred)

## Get the result of any function you want to

hl = evaluator.hamming_loss()
mcc = evaluator.matthews_correlation_coefficient()
specificity = evaluator.specificity_score()

print(f"HML: {hl}, MCC: {mcc}, specificity: {specificity}")

#!/usr/bin/env python
# Created by "Thieu" at 11:34, 23/05/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

# Rows count true classes and columns count predicted classes. The diagonal counts correct predictions.
# The binary example has three correct zeros and one correct one. The label mapping identifies each row in the animal example.
from permetrics.classification import ClassificationMetric

y_true = [0, 1, 0, 0, 1, 0]
y_pred = [0, 1, 0, 0, 0, 1]

evaluator = ClassificationMetric(y_true, y_pred)
cm = evaluator.confusion_matrix()
print(cm)

print("======================================")

y_true = ["cat", "ant", "cat", "cat", "ant", "bird", "bird", "bird"]
y_pred = ["ant", "ant", "cat", "cat", "ant", "cat", "bird", "ant"]

evaluator = ClassificationMetric(y_true, y_pred)
cm = evaluator.confusion_matrix()
print(cm)

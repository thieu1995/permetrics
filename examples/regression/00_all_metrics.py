#!/usr/bin/env python
# Created by "Thieu" at 11:37, 25/03/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

# The six readings are temperatures in degrees. The predicted total exceeds the observed total by one.
# CRM expresses the difference relative to the observed total. Zero means the two totals match.
import numpy as np
from permetrics.regression import RegressionMetric

y_true = np.array([3, -0.5, 2, 7, 5, 6])
y_pred = np.array([2.5, 0.0, 2, 8, 5, 6])

# y_true = np.array([[3, 0.0, 2], [1, 2, 3]])
# y_pred = np.array([[3, 0.0, 2], [1, 2, 3]])

evaluator = RegressionMetric()

print("Coefficient of residual mass", evaluator.coefficient_of_residual_mass(y_true, y_pred))
print("CRM alias", evaluator.CRM(y_true, y_pred))

# Use the registry for the full, up-to-date list of short names.
print(sorted(RegressionMetric.get_support("all", verbose=False)))

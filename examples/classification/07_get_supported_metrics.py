#!/usr/bin/env python
# Created by "Thieu" at 09:34, 04/08/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

# Use the registry to choose a metric before collecting predictions.
# AS is accuracy. Its best value is 1, so a larger value is better.
from permetrics import ClassificationMetric

ascore = ClassificationMetric.get_support(name="AS", verbose=False)
print(ascore)

all_metrics = ClassificationMetric.get_support(name="all", verbose=False)
print(all_metrics)

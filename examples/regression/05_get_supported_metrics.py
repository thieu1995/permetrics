#!/usr/bin/env python
# Created by "Thieu" at 09:40, 04/08/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

# The registry describes each measure without needing observations.
# The best RMSE is zero. Its units are the same as those of the target.
from permetrics import RegressionMetric

rmse = RegressionMetric.get_support(name="RMSE", verbose=False)
print(rmse)

all_metrics = RegressionMetric.get_support(name="all", verbose=False)
print(all_metrics)

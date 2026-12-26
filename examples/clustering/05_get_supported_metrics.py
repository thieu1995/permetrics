#!/usr/bin/env python
# Created by "Thieu" at 09:23, 04/08/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

# Inspect the registry before choosing an index. BHI measures dispersion within the proposed clusters.
# Its best value is zero. Other measures such as silhouette have the opposite direction.
from permetrics import ClusteringMetric

bhi = ClusteringMetric.get_support(name="BHI", verbose=False)
print(bhi)

all_metrics = ClusteringMetric.get_support(name="all", verbose=False)
print(all_metrics)

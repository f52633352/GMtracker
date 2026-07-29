# Stage 11 FAPMatcher-SG

Stage 11 integrates FAPMatcher with the validated SuperGlue ScanNet-mini
backbone. It is not original GMatcher reproduction.

SuperGlue provides candidate confidence and a working ScanNet image-matching
signal. FAPMatcher-SG adds ScanNet LLM/Student importance, descriptor diffusion
forgetting, edge forgetting, measured clean-vs-forgotten sensitivity,
sensitivity-weighted candidate compression, local matching, and aggregation.

This stage must not be described as an improvement over the original ScanNet
GMatcher/QuadTree paper unless that original baseline is separately reproduced.

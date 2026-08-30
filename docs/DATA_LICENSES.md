# Data licenses and attribution

## Criteo Uplift Prediction Dataset v2.1

The unbiased dataset was published by Criteo AI Lab for the paper “A Large Scale Benchmark for Uplift Modeling” (Diemert, Betlei, Renaudin, and Amini, 2018). Criteo’s page applies the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 license. ADAPT-MKT uses it for noncommercial scientific evaluation. The raw file and row-level derivatives are excluded from Git; aggregate research results retain attribution and the source/license link.

## Google Meridian simulated sample data

The geo-level sample is downloaded from the official Google Meridian repository and used to qualify the real Meridian ingestion, modeling, and optimization interfaces. Its exact retrieval URL and content hash are recorded in `data/manifests/datasets.json`.

## Meta GeoLift resources

GeoLift source and bundled example data will be installed from the official `facebookincubator/GeoLift` repository into an isolated R environment. The exact Git commit and package licenses will be recorded after installation and before E11.

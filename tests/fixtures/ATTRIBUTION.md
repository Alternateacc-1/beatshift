# Test fixtures: attribution

`golden_mitdb_101.npy` and `golden_mitdb_201.npy` are 30-second excerpts of the MLII lead
of records 101 (from 0 s) and 201 (from 1205 s) of the MIT-BIH Arrhythmia Database,
version 1.0.0, both in the DS1 training half. They are the physical signal in mV at
360 Hz, saved as float64 NumPy arrays; nothing else was changed. `golden.json` holds the
model output expected for them.

The MIT-BIH Arrhythmia Database is available from PhysioNet under the Open Data Commons
Attribution License v1.0 (ODC-By 1.0): https://opendatacommons.org/licenses/by/1-0/

Citations requested on the database page (https://physionet.org/content/mitdb/1.0.0/):

- Moody G, Mark R. MIT-BIH Arrhythmia Database (version 1.0.0). PhysioNet (2005).
  RRID:SCR_007345. https://doi.org/10.13026/C2F305
- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Engineering in
  Medicine and Biology Magazine 20(3):45-50 (May-June 2001). PMID: 11446209.
- The standard PhysioNet citation given on that page.

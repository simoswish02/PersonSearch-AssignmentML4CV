"""EDA utilities for the PRW dataset (PRW_Dataset_EDA.ipynb).

Submodules
----------
prw_loader   : raw parsing of the PRW files (.mat split and annotation
               files, query_info.txt, query_box/ crops, frame naming
               convention) plus dataset root resolution.
eda_analysis : pandas computations over the parsed data (split summaries,
               comparison with the official table, identity, camera and
               temporal statistics, query set properties).
eda_plots    : matplotlib figures, one function per figure.

The modules read the dataset exactly as it is shipped, with no filtering
and no assumption taken from any downstream model. They depend only on
numpy, pandas, scipy, PIL and matplotlib. Import them explicitly:

    from eda_utils import prw_loader, eda_analysis, eda_plots
"""

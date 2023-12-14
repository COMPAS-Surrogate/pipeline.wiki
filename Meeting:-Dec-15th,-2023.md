* [Last meeting](https://github.com/COMPAS-Surrogate/pipeline/wiki/Meeting:-Nov-2nd,-2023)
* Avi's main progress Dec 12-14:
    * Refactor LnL computation
    * slurm utils for pipeline
    * faster acquisition function test cases [(see this test)](https://github.com/COMPAS-Surrogate/pipeline/blob/main/tests/test_aSF_1d_pipeline.py)

* QUESTIONS:
    * Multiple dimension acquisition function?
    * Go over params to be used--> ["aSF", "dSF", "mu_z", "sigma_z"]??
          * https://www.praescientem.com.au/publications/Riley_2023_ApJ_950_80.pdf
          * it should be mu0 sigma0 
    * Ask about using posteriors vs list of 'delta' functions of Mc-Z mock observations
    * Ilya's suggestion for faster bootstraps? 
    * code design for acquisition functions for generalized models? Where should this code live? 


* Remaining TODOs:
    * DNN model for [Sf params] --> [Lnl, unc] (output both)
    * testing out multi-D acquisition function... 


Things to discuss:
- [COMPAS surrogate results](#compas-surrogate-results)
- [GP with uncertain inputs](#gp-with-uncertain-inputs)
- [Acquisition function](#acquisition-functions)




## Code overview

All repos here: https://github.com/COMPAS-Surrogate/

- LnL computer:
    - Generates training data (runs cosmic-int, saves matrices, computes LnL)
    - Generate matrices with `make_detection_matricies --aSF 0.1 --dSf ...`
    - Or `make_detection_matricies --param_csv data.csv`
    - After, `compute_lnl --detection-matrices matrices.hdf --data universe.hdf`
    - **QS: Maybe just save LnL, don't bother saving matrices?**
    - **TODO: add in slurm generator** 

- LnL surrogate:
    - Contains surrogate models (GPFlow, SklearnGP, SklearnMLP, TfDNN) 
    - Contains acquisition-functions (not working for more than 1D atm) 

- Pipeline:
   - Will contain slurm pipeline builder for N repetitions of `Compute + Surrogate + acquisition`  
   - Currently contains bunch of python manual testing workflows
   

## COMPAS surrogate results

Without incorporating LnL uncertainty, results "look" ok, but validation error is high (overfitting)
![](https://avivajpeyi.github.io/compas_al_expts/_images/sampling_summary.png)

Currently, the LnL + unc surrogate has a high training error (even with some random points) 
Something is going wrong in the GP surrogate model.

## GP with uncertain inputs

Currently testing with `GPFlow` (a 'deep' GP) and `sklearn.GP`

- GPs perform well when not using uncertain inputs (LnL unc), and perform well in 1D (with uncertain inputs).  
- GPs not performing well with 2+D with uncertain inputs...


### QS
1. What about a DNN with two outputs (lnl + lnl unc) ? 
2. What about bootstrapping the surrogate outputs (train N surrogates with different data, combine results + get LnL unc) 
3. What about adding a "Noise" kernel to the GP? Do we expect the noise to be Gaussian? _NO NEED FOR BOOTSTRAPS__??


## Acquisition functions: 
Instead of coding our [own](https://avivajpeyi.github.io/compas_al_expts/al_and_gps.html), maybe we can leverage pre-existing BO tools? (note: some of these require a GP to be trained using an MCMC)

- https://modal-python.readthedocs.io/en/latest/content/examples/active_regression.html?highlight=regression%20multiple%20dimension#Active-regression


- https://docs.jaxgaussianprocesses.com/examples/bayesian_optimisation/#a-more-challenging-example-the-six-hump-camel-function
<img width="592" alt="Screen Shot 2023-11-02 at 12 22 07 pm" src="https://github.com/COMPAS-Surrogate/pipeline/assets/15642823/7425ebae-895a-4e1d-ab3c-a550171dd551">
<img width="609" alt="Screen Shot 2023-11-02 at 12 21 58 pm" src="https://github.com/COMPAS-Surrogate/pipeline/assets/15642823/06f9724b-ac78-4d2c-9098-033da4c5cfaf">




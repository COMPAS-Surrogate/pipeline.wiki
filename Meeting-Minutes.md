# Dec 15, 2023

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



# Nov 2, 2023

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

- Without incorporating LnL uncertainty, results "look" ok, but the validation error is high (overfitting)
![](https://avivajpeyi.github.io/compas_al_expts/_images/sampling_summary.png)

- LnL + unc surrogate has a high training error (even with some random points) 
- **Something is going wrong in the GP surrogate model.**

## GP with uncertain inputs

Currently testing with `GPFlow` (a 'deep' GP) and `sklearn.GP`

- GPs perform well when not using uncertain inputs (LnL unc), and perform well in 1D (with uncertain inputs).  
- GPs not performing well with 2+D with uncertain inputs...




### QS
1. What about a DNN with two outputs (lnl + lnl unc) ? 
2. What about bootstrapping the surrogate outputs (train N surrogates with different data, combine results + get LnL unc) 
3. What about adding a "Noise" kernel to the GP? Do we expect the noise to be Gaussian? _NO NEED FOR BOOTSTRAPS__??



| Name                                      | Image                                                                                                   |
|-------------------------------------------|--------------------------------------------------------------------------------------------------------|
| gpflow_quadratic_uncFalse_n20             | ![Image](https://github.com/COMPAS-Surrogate/pipeline/assets/15642823/89ea204f-a264-4052-9300-9bb1d4645489) |
| gpflow_quadratic_uncFalse_n50             | ![Image](https://github.com/COMPAS-Surrogate/pipeline/assets/15642823/f53d0e91-d6e3-459f-8d0d-aef7b26de19b) |
| gpflow_quadratic_uncTrue_n20              | ![Image](https://github.com/COMPAS-Surrogate/pipeline/assets/15642823/0b2592b0-4fba-400b-ac24-2188975e9edb) |
| gpflow_quadratic_uncTrue_n50              | ![Image](https://github.com/COMPAS-Surrogate/pipeline/assets/15642823/9ffc37e3-5c4d-469b-b24e-707efb95f60c) |
| sklearngp_quadratic_uncFalse_n10          | ![Image](https://github.com/COMPAS-Surrogate/pipeline/assets/15642823/323f0314-48d8-4a7f-83e8-d75f4926cc86) |
| sklearngp_quadratic_uncFalse_n20          | ![Image](https://github.com/COMPAS-Surrogate/pipeline/assets/15642823/7de0802d-6a6a-4a53-8717-5a4747cad7fa) |
| sklearngp_quadratic_uncFalse_n50          | ![Image](https://github.com/COMPAS-Surrogate/pipeline/assets/15642823/5288cc0a-b8af-4f60-80e4-898132ad7bf4) |
| sklearngp_quadratic_uncTrue_n10           | ![Image](https://github.com/COMPAS-Surrogate/pipeline/assets/15642823/06e43236-799b-466c-82b0-926db2929e5d) |
| sklearngp_quadratic_uncTrue_n20           | ![Image](https://github.com/COMPAS-Surrogate/pipeline/assets/15642823/5ed213c3-09fd-4202-b747-763266bc5742) |
| sklearngp_quadratic_uncTrue_n50           | ![Image](https://github.com/COMPAS-Surrogate/pipeline/assets/15642823/190db3ab-8bba-44cb-b48e-bdac55e54ab3) |
| gpflow_n10                               | ![Image](https://github.com/COMPAS-Surrogate/pipeline/assets/15642823/018f9aee-920e-4f08-9f62-9fdd2f66fc31) |
| gpflow_n25                               | ![Image](https://github.com/COMPAS-Surrogate/pipeline/assets/15642823/73a183fd-27e1-4740-95b6-5636dba45b50) |
| gpflow_n50                               | ![Image](https://github.com/COMPAS-Surrogate/pipeline/assets/15642823/da49c8ae-6980-4d1d-b9a7-157370c24f96) |
| sklearngp_n10                            | ![Image](https://github.com/COMPAS-Surrogate/pipeline/assets/15642823/5b47f8e4-63fb-472c-a998-a3c3d100f8d0) |
| sklearngp_n25                            | ![Image](https://github.com/COMPAS-Surrogate/pipeline/assets/15642823/b7920b37-f715-4381-a07b-f0b8b956b818) |
| sklearngp_n50                            | ![Image](https://github.com/COMPAS-Surrogate/pipeline/assets/15642823/8e3aae40-670f-4851-a1f0-b3e0dbf04d1c) |



## Acquisition functions: 
Instead of coding our [own](https://avivajpeyi.github.io/compas_al_expts/al_and_gps.html), maybe we can leverage pre-existing BO tools? (note: some of these require a GP to be trained using an MCMC)

- https://modal-python.readthedocs.io/en/latest/content/examples/active_regression.html?highlight=regression%20multiple%20dimension#Active-regression
- https://gpax.readthedocs.io/en/latest/examples.html

- https://docs.jaxgaussianprocesses.com/examples/bayesian_optimisation/#a-more-challenging-example-the-six-hump-camel-function
<img width="592" alt="Screen Shot 2023-11-02 at 12 22 07 pm" src="https://github.com/COMPAS-Surrogate/pipeline/assets/15642823/7425ebae-895a-4e1d-ab3c-a550171dd551">
<img width="609" alt="Screen Shot 2023-11-02 at 12 21 58 pm" src="https://github.com/COMPAS-Surrogate/pipeline/assets/15642823/06f9724b-ac78-4d2c-9098-033da4c5cfaf">




# Aug 13, 2023


|          |          |           |          |
|----------|----------|-----------|----------|
| ![d1_ei] | ![d1_th] | ![d1_ucb] | ![d1_ue] |
| ![d2_ei] | ![d2_th] | ![d2_ucb] | ![d2_ue] |           
| ![d3_ei] | ![d3_th] | ![d3_ucb] | ![d3_ue] |          
                                         


|     | D1        | D2        | D3        |
|-----|-----------|-----------|-----------|
| EI  | ![d1_ei]  | ![d2_ei]  | ![d3_ei]  |
| TH  | ![d1_th]  | ![d2_th]  | ![d3_th]  |
| UCB | ![d1_ucb] | ![d2_ucb] | ![d3_ucb] |
| UE  | ![d1_ue]  | ![d2_ue]  | ![d3_ue]  |


[d1_ei]:https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/2cda4d1b-6cb0-4ce5-96b5-48d9cbf0790c
[d1_th]:https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/97bc210f-c29c-4b12-8c7f-a3bb8b5abd47
[d1_ucb]:https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/e1943785-7ea4-4079-99d3-29abb2041a1d
[d1_ue]:https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/9f6a16cb-0be3-4a0c-8472-53e30e3bcc63

[d2_ei]:https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/7ef729fc-8f95-40cb-b1a2-e1171eceec43
[d2_th]:https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/7e9a36a5-d4d6-4593-a9d3-2ce706ccb5dc
[d2_ucb]:https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/42e89e23-1e5b-44e0-a78b-259f52869c16
[d2_ue]:https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/bd35eded-89c0-4f5c-a080-04010230e463

[d3_ei]:https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/da7ad5b4-820b-4ce9-9680-1cf7cd50ed4f
[d3_th]:https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/aa33ad19-e249-44d8-b5ee-f628a12266a8
[d3_ucb]:https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/d6184215-0e05-4388-88bb-82228ea6b200
[d3_ue]:https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/2691afbf-76d5-4168-b6e5-d5a210f31a2e





```



`![dataset_1_ei](https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/2cda4d1b-6cb0-4ce5-96b5-48d9cbf0790c)`
`![dataset_1_thompson](https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/97bc210f-c29c-4b12-8c7f-a3bb8b5abd47)`
`![dataset_1_ucb](https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/e1943785-7ea4-4079-99d3-29abb2041a1d)`
`![dataset_1_ue](https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/9f6a16cb-0be3-4a0c-8472-53e30e3bcc63)`


`![dataset_2_ei](https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/7ef729fc-8f95-40cb-b1a2-e1171eceec43)`
`![dataset_2_thompson](https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/7e9a36a5-d4d6-4593-a9d3-2ce706ccb5dc)`
`![dataset_2_ucb](https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/42e89e23-1e5b-44e0-a78b-259f52869c16)`
`![dataset_2_ue](https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/bd35eded-89c0-4f5c-a080-04010230e463)`




`![dataset_3_ei](https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/da7ad5b4-820b-4ce9-9680-1cf7cd50ed4f)`
`![dataset_3_thompson](https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/aa33ad19-e249-44d8-b5ee-f628a12266a8)`
`![dataset_3_ucb](https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/d6184215-0e05-4388-88bb-82228ea6b200)`
`![dataset_3_ue](https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/2691afbf-76d5-4168-b6e5-d5a210f31a2e)`



![d1_goodqUCB](https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/2be19245-50e4-482a-8979-e171ae33103b)
![d1_badqUCB](https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/cb9a7e54-c71b-4d4d-8229-387f2f53450e)
![d1_mse](https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/c1858c15-2219-40f5-975f-228e329f3f78)
![d2_mse](https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/881896f6-42e4-4ab9-b56c-c69190a60443)
![d3_mse](https://github.com/avivajpeyi/compas_ml_surrogate/assets/15642823/58cb8d2c-315e-4276-ae2c-77a030655686)


```




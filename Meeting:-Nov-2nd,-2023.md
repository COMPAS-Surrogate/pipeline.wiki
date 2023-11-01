Things to discuss:
- [COMPAS surrogate results (no bayesian optimiazation, no uncertainty)](https://avivajpeyi.github.io/compas_al_expts/compas_al/ml_training_and_inference.html)
- GP with uncertain inputs (1d works, 2d not so great...)
- Acquisition function



## Acquisition functions: 
instead of coding our [own](https://avivajpeyi.github.io/compas_al_expts/al_and_gps.html), maybe we can leverage pre-existing BO tools? (note: some of these require a GP to be trained using an MCMC)

- https://modal-python.readthedocs.io/en/latest/content/examples/active_regression.html?highlight=regression%20multiple%20dimension#Active-regression


- https://docs.jaxgaussianprocesses.com/examples/bayesian_optimisation/#a-more-challenging-example-the-six-hump-camel-function
<img width="592" alt="Screen Shot 2023-11-02 at 12 22 07 pm" src="https://github.com/COMPAS-Surrogate/pipeline/assets/15642823/7425ebae-895a-4e1d-ab3c-a550171dd551">
<img width="609" alt="Screen Shot 2023-11-02 at 12 21 58 pm" src="https://github.com/COMPAS-Surrogate/pipeline/assets/15642823/06f9724b-ac78-4d2c-9098-033da4c5cfaf">

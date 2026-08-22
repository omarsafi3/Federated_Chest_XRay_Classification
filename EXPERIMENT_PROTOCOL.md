# Pre-registered Experiment Protocol

## Objective

Test whether inverse validation-loss aggregation improves four-client chest X-ray classification compared with standard sample-weighted FedAvg, under both approximately IID and controlled label-skewed client partitions.

## Fixed data

- Classes: COVID-19, Normal, Pneumonia-Bacterial, Pneumonia-Viral.
- Training source: the supplied `train` split only.
- Validation: supplied `valid` split; used for checkpoint selection and convergence.
- Test: supplied `test` split; not used for checkpoint selection.
- Exact duplicate handling: exclude redundant training duplicates and training files exactly duplicated in test; record every exclusion.
- Client membership: fixed partition seed 42 for every training seed.

## Partitions

1. Class-stratified random four-client allocation, preserving global class imbalance.
2. Dirichlet label-distribution allocation with alpha 0.5 and at least five samples of every class on every client.

## Training

- Architecture: corrected multi-scale SE-ResNet50V2.
- Image size: 224 x 224 RGB.
- ImageNet initialization for ResNet50V2.
- First 100 backbone layers frozen.
- Adam, learning rate 1e-4.
- Batch size 8.
- 10 local epochs per federated round.
- 10 federated rounds.
- Training seeds: 42, 123, 2025.
- All methods within a seed use the same saved initial weights.

## Compared methods

- Centralized training on the union of all client files.
- Standard sample-weighted FedAvg.
- Client aggregation proportional to inverse shared-validation loss.

## Primary outcome

Test macro-F1 at the checkpoint with the lowest validation loss.

## Secondary outcomes

- Test balanced accuracy.
- Test accuracy.
- Class confusion matrix.
- First validation round reaching 95% of the run's best validation balanced accuracy.

## Reporting

- Report every completed seed.
- Report mean and sample standard deviation across the three seeds.
- Do not describe the random partition as non-IID.
- Describe the Dirichlet partition explicitly as a controlled non-IID label-distribution experiment.
- Do not preserve historical CV numbers unless supported by the completed results under this protocol.

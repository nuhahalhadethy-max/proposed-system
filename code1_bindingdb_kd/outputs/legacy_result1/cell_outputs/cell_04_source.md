## Model training pipeline

The next cell cleans and aggregates BindingDB measurements, prepares ESM2
protein embeddings and molecular graphs, trains the model, evaluates all three
held-out metrics, saves checkpoints/curves, and defines the explainability API.

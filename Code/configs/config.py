# Configuration Management

# URI for accessing MLflow tracking server where experiments are logged
remote_server_uri = "./results/mlruns"

# Name to register trained model under in MLflow or similar system
registered_model_name = "5-run-UQ BPINN extras"

# Name for the MLflow run, used for logging purposes
mlflow_run_name = "Samples_05"


# model artifact paths
checkpoint_path = "./results/BPINN/model_artifact/Checkpoints/aging_temperature.ckpt"
ckpt_path = "./results/BPINN/model_artifact/Checkpoints"
history_path = "./results/BPINN/model_artifact/History/training_history.pkl"
his_path = "./results/BPINN/model_artifact/History"
data_path = "./results/BPINN/model_artifact/Data"
models_path = "./results/BPINN/model_artifact/Model"

# Path to save output images from analyses or model results
img_path = "./results/BPINN/experiment/img"

# Path to store various result files
results_path = "./results/BPINN/experiment"
model_artifacts_path = "./results/BPINN/model_artifact"

# Data
fem_path = "./data/raw/FEM81X5760.csv"
input_fem_path = "./data/raw/input_fem.csv"
op_data_path = "./data/raw/RFE1T.zip"
vanilla_path = "./data/raw/TOTpred_runno_rba_1.csv"
factory_path = "./data/raw/200214_CA_304632_fibra+sensores.xlsx"

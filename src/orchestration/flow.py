from prefect import flow, task
import os
import subprocess
import sys


@task
def run_training():
    env = os.environ.copy()
    env["MLFLOW_TRACKING_URI"] = env.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    subprocess.check_call([sys.executable, "-m", "src.train"], env=env)


@task
def run_monitoring():
    subprocess.check_call([sys.executable, "-m", "src.monitoring"])


@flow(name="iris-mlops-flow")
def main():
    run_training()
    run_monitoring()


if __name__ == "__main__":
    main()

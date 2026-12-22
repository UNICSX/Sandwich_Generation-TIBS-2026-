# This will re-run the entire project excluding the donwloading market data part.
# Write "python run_pipeline.py --skip-training"
import subprocess
import sys
import argparse


def run_script(script_path):
    print(f"\nRunning: {script_path}\n")
    result = subprocess.run([sys.executable, script_path])

    if result.returncode != 0:
        print(f"Error running {script_path}")
        sys.exit(1)


def main():

    parser = argparse.ArgumentParser(description="WealthBridge Pipeline")
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip preprocessing and model training"
    )

    args = parser.parse_args() # It will read what u have written in the terminal

    if not args.skip_training:

        print("\n🔧 Running training pipeline...\n")

        # Step 1 - Preprocess market data
        run_script("feature_engineering/preprocess_market.py")

        # Step 2 - Prepare LSTM data
        run_script("feature_engineering/prepare_lstm_data.py")

        # Step 3 - Train LSTM model
        run_script("models/market_lstm_model/train_lstm.py")

        # Step 4 - Train user risk model
        run_script("models/user_risk_model/train_user_model.py")

    else:
        print("\n⚡ Skipping training — launching system directly...\n")

    print("\n🚀 Launching WealthBridge Dashboard...\n")

    subprocess.run(["streamlit", "run", "dashboard/app.py"])


if __name__ == "__main__":
    main()
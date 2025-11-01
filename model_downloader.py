import os
import argparse  # Import argparse
from huggingface_hub import snapshot_download
from huggingface_hub.utils import HfHubHTTPError  # Updated this import

# --- Configuration ---
# This is the local folder where the model will be saved
LOCAL_DIR = "./model/"
# ---------------------

def download_model(model_id):
    """
    Downloads the specified Hugging Face model snapshot.
    
    This function assumes you have already logged in via `huggingface-cli login`.
    """
    print(f"Starting download for: {model_id}")
    print(f"Saving to: {LOCAL_DIR}")
    
    # Create the directory if it doesn't exist
    os.makedirs(LOCAL_DIR, exist_ok=True)

    try:
        # snapshot_download downloads the entire repository
        # It will automatically use your cached token from `huggingface-cli login`
        snapshot_download(
            repo_id=model_id,
            local_dir=LOCAL_DIR,
            local_dir_use_symlinks=False,  # Set to False for better Windows compatibility
            ignore_patterns=["*.gguf", "*.GGUF"], # Ignore GGUF files, if any
        )
        print(f"\n✅ Successfully downloaded model to {LOCAL_DIR}")

    except HfHubHTTPError as e:  # Updated this exception
        print(f"\n--- 🛑 DOWNLOAD FAILED (HTTP Error) ---")
        print(f"Failed to access repository: {model_id}")
        print(f"Error details: {e}")
        print("\nPlease ensure a few things:")
        print(f"1. The model repository '{model_id}' exists.")
        print(f"2. You have accepted the license (if any) on the model page: https://huggingface.co/{model_id}")
        print("3. You are logged in via your terminal: `huggingface-cli login`")
    except Exception as e:
        print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Download a model from Hugging Face Hub.")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="The repository ID of the model to download (e.g., 'meta-llama/Meta-Llama-3.1-8B-FP16')."
    )
    
    args = parser.parse_args()
    
    # Call the download function with the model ID from the command line
    download_model(args.model)


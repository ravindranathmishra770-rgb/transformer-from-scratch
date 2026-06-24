# ==========================================
# CRITICAL OS BUG FIXES (MUST BE AT THE VERY TOP)
# ==========================================
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import warnings
warnings.filterwarnings("ignore")

import torch
import json

# We import the training function so we don't have to run two separate scripts manually
from train import execute_training 

def package_and_save():
    print("--- INITIALIZING ENTERPRISE PACKAGING ---")
    
    # 1. Run the training to get a fresh, trained model
    model, tokenizer = execute_training()
    
    # 2. Setup Directory
    save_dir = "my_transformer_v1"
    os.makedirs(save_dir, exist_ok=True)

    # 3. Save Configuration (JSON)
    config = {
        "vocab_size": tokenizer.vocab_size,
        "d_model": 16,
        "architecture_version": "1.0",
        "author": "Student"
    }
    config_path = os.path.join(save_dir, "config.json")
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=4)
    print(f"Configuration saved to {config_path}")

    # 4. Save Weights (PyTorch State Dict)
    weights_path = os.path.join(save_dir, "model_weights.pt")
    torch.save(model.state_dict(), weights_path)
    print(f"Model weights saved to {weights_path}")
    
    print("\nSUCCESS! Check your VS Code file explorer for the 'my_transformer_v1' folder.")

if __name__ == "__main__":
    package_and_save()
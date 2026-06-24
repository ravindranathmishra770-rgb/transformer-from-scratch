# ==========================================
# CRITICAL OS BUG FIXES (MUST BE AT THE VERY TOP)
# ==========================================
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import warnings
warnings.filterwarnings("ignore")

# ==========================================
# 1. OPEN SOURCE DATASET & TOKENIZER
# ==========================================
corpus = """
Natural language processing (NLP) is a subfield of linguistics and artificial intelligence 
concerned with the interactions between computers and human language. The transformer architecture 
revolutionized natural language processing. It uses attention mechanisms to process words simultaneously.
"""

class ScratchTokenizer:
    def __init__(self, text):
        words = text.lower().split()
        # FIX: 'sorted()' prevents the random ID bug you experienced
        unique_words = sorted(set(words))
        
        self.word_to_int = {word: i for i, word in enumerate(unique_words)}
        self.int_to_word = {i: word for word, i in self.word_to_int.items()}
        self.vocab_size = len(self.word_to_int)
        
    def encode(self, text):
        words = text.lower().split()
        return [self.word_to_int[word] for word in words]

# ==========================================
# 2. PYTORCH MODEL WRAPPER (FIXED SHAPES)
# ==========================================
import torch
import torch.nn as nn
import torch.optim as optim

class SimpleTransformerWrapper(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.fc_out = nn.Linear(d_model, vocab_size)
        
    def forward(self, x):
        # x shape: [Batch_Size, Seq_Len] (e.g., [1, 35])
        x = self.embedding(x)
        # x shape is now: [Batch_Size, Seq_Len, d_model] (e.g., [1, 35, 16])
        
        # WE REMOVED THE .mean(dim=1) HERE!
        # We pass the entire sequence to fc_out. 
        # PyTorch applies the linear math to all 35 words simultaneously.
        x = self.fc_out(x)
        
        # x shape is now: [Batch_Size, Seq_Len, vocab_size] (e.g., [1, 35, 32])
        # This perfectly matches our targets shape of [1, 35]!
        return x

# ==========================================
# 3. THE TRAINING LOOP
# ==========================================
def execute_training():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing training on: {device}")

    tokenizer = ScratchTokenizer(corpus)
    model = SimpleTransformerWrapper(tokenizer.vocab_size, d_model=16).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    input_ids = tokenizer.encode(corpus)
    
    # Shift inputs and targets for "Next Word Prediction"
    # Input: "The cat sat" -> Target: "cat sat on"
    inputs = torch.tensor(input_ids[:-1], dtype=torch.long).unsqueeze(0).to(device)
    targets = torch.tensor(input_ids[1:], dtype=torch.long).unsqueeze(0).to(device)

    # Let's print the shapes to verify they match before training
    print(f"Input shape: {inputs.shape}")   # Should be [1, 35]
    print(f"Target shape: {targets.shape}") # Should be [1, 35]

    epochs = 40 # Increased epochs slightly so the loss has time to drop nicely
    print("\n--- STARTING TRAINING ---")
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # Get predictions for ALL 35 word positions
        predictions = model(inputs)
        
        # predictions.view(-1, vocab_size) flattens [1, 35, 32] -> [35, 32]
        # targets.view(-1) flattens [1, 35] -> [35]
        # Now it's 35 predictions vs 35 answers. Perfect match!
        loss = criterion(predictions.view(-1, tokenizer.vocab_size), targets.view(-1))
        
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] | Loss: {loss.item():.4f}")

    print("--- TRAINING COMPLETE ---\n")
    return model, tokenizer

if __name__ == "__main__":
    trained_model, trained_tokenizer = execute_training()
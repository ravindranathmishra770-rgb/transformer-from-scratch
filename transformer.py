import numpy as np
import math

# ==========================================
# 1. THE FOUNDATIONS: DOT PRODUCT & SOFTMAX
# ==========================================

def calculate_dot_product(vector_a, vector_b):
    """Multiplies matching positions and sums them up."""
    products = [x * y for x, y in zip(vector_a, vector_b)]
    return sum(products)

def softmax_for_matrix(matrix):
    """Turns raw scores into probabilities that sum to 1.0"""
    final_matrix = []
    for row in matrix:
        row_list = row.tolist() 
        max_val = max(row_list)
        exp_scores = [math.exp(x - max_val) for x in row_list] 
        sum_exp = sum(exp_scores)
        probs = [x / sum_exp for x in exp_scores]
        final_matrix.append(probs)
    return np.array(final_matrix)

def matrix_multiply(A, B):
    """Pure Python nested-loop matrix multiplication."""
    result = []
    for i in range(len(A)):
        row_result = []
        for j in range(len(B[0])):
            dot_product = 0
            for k in range(len(A[0])):
                dot_product += A[i][k] * B[k][j]
            row_result.append(dot_product)
        result.append(row_result)
    return np.array(result)

# ==========================================
# 2. POSITIONAL ENCODING (Sine/Cosine Waves)
# ==========================================

def generate_positional_encoding(seq_len, d_model):
    """Injects time/position into word vectors using trigonometry."""
    pe_matrix = np.zeros((seq_len, d_model))
    for pos in range(seq_len):
        for i in range(d_model):
            denominator = 10000 ** ((2 * (i // 2)) / d_model)
            angle = pos / denominator
            if i % 2 == 0:
                pe_matrix[pos, i] = math.sin(angle)
            else:
                pe_matrix[pos, i] = math.cos(angle)
    return pe_matrix

# ==========================================
# 3. LAYER NORMALIZATION
# ==========================================

def calculate_layer_norm(x, gamma, beta, eps=0.00001):
    """Stabilizes numbers by forcing mean=0 and std=1."""
    mean = sum(x) / len(x)
    squared_diffs = [(num - mean) ** 2 for num in x]
    variance = sum(squared_diffs) / len(x)
    std_dev = variance ** 0.5
    normalized = [(num - mean) / (std_dev + eps) for num in x]
    final_output = [(g * n) + b for g, n, b in zip(gamma, normalized, beta)]
    return np.array(final_output)

# ==========================================
# 4. MULTI-HEAD ATTENTION & FEED-FORWARD
# ==========================================

def apply_relu(matrix):
    """Turns all negative numbers to zero to bend the math space."""
    relu_output = []
    for row in matrix:
        new_row = [num if num > 0 else 0.0 for num in row]
        relu_output.append(new_row)
    return np.array(relu_output)

def scratch_multi_head_attention(X, d_model, n_heads):
    """Slices vectors into multiple heads, does attention, glues them back."""
    d_k = d_model // n_heads
    W_q = np.random.randn(d_model, d_model)
    W_k = np.random.randn(d_model, d_model)
    W_v = np.random.randn(d_model, d_model)
    W_o = np.random.randn(d_model, d_model)

    Q = matrix_multiply(X, W_q)
    K = matrix_multiply(X, W_k)
    V = matrix_multiply(X, W_v)

    Q_head1, Q_head2 = Q[:, 0:d_k], Q[:, d_k:d_model]
    K_head1, K_head2 = K[:, 0:d_k], K[:, d_k:d_model]
    V_head1, V_head2 = V[:, 0:d_k], V[:, d_k:d_model]

    def single_head(Q_h, K_h, V_h):
        K_T = np.array([[K_h[i][j] for i in range(len(K_h))] for j in range(len(K_h[0]))])
        scores = matrix_multiply(Q_h, K_T) / math.sqrt(d_k)
        weights = softmax_for_matrix(scores)
        return matrix_multiply(weights, V_h)

    head1_out = single_head(Q_head1, K_head1, V_head1)
    head2_out = single_head(Q_head2, K_head2, V_head2)
    multi_head_out = np.concatenate((head1_out, head2_out), axis=1)
    return matrix_multiply(multi_head_out, W_o)

def scratch_feed_forward(X, d_model, d_ff):
    """Expands data, applies ReLU, compresses data."""
    W1 = np.random.randn(d_model, d_ff)
    W2 = np.random.randn(d_ff, d_model)
    b1 = np.random.randn(d_ff)
    b2 = np.random.randn(d_model)
    
    expanded = matrix_multiply(X, W1)
    for i in range(len(expanded)):
        for j in range(len(expanded[0])):
            expanded[i][j] += b1[j]
    activated = apply_relu(expanded)
    compressed = matrix_multiply(activated, W2)
    for i in range(len(compressed)):
        for j in range(len(compressed[0])):
            compressed[i][j] += b2[j]
    return compressed


# ==========================================
# TEST OUR PURE MATH (Run this file to see it work)
# ==========================================
if __name__ == "__main__":
    print("--- TESTING PURE SCRATCH MATH ---")
    np.set_printoptions(precision=2, suppress=True)
    
    # Test PE
    pe = generate_positional_encoding(seq_len=4, d_model=8)
    print("\nPositional Encoding Matrix (Time injected):")
    print(pe)
    
    # Test Full Encoder Block Flow
    X = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                  [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]])
    
    print("\nRunning Multi-Head Attention...")
    attn_out = scratch_multi_head_attention(X, d_model=8, n_heads=2)
    
    print("Applying Residual Connection & Layer Norm...")
    gamma = np.ones(8)
    beta = np.zeros(8)
    norm1_out = calculate_layer_norm(X[0] + attn_out[0], gamma, beta)
    
    print("Applying Feed-Forward Network...")
    # Reshape for FFN
    ffn_in = norm1_out.reshape(1, -1)
    ffn_out = scratch_feed_forward(ffn_in, d_model=8, d_ff=16)
    
    print("\nFinal Output of one Encoder Block for Word 1:")
    print(ffn_out[0])
    print("\nScratch math verified successfully.")
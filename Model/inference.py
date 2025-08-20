# inference.py
import torch
import torch.nn as nn
import pickle
import numpy as np

# Định nghĩa lại class ChessMovePredictor (phải khớp với mô hình đã huấn luyện)


class ChessMovePredictor(nn.Module):
    def __init__(self, vocab_size, embed_dim=256, num_heads=8, num_layers=6, max_moves=80):
        super(ChessMovePredictor, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_encoding = nn.Parameter(torch.zeros(1, max_moves, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        x = self.embedding(x) + self.pos_encoding
        x = self.transformer(x)
        x = x[:, -1, :]  # Lấy embedding của nước đi cuối
        x = self.fc(x)
        return x

# Hàm inference


def inference(model_path, mapping_path, input_moves, max_moves=80, top_k=1, device='cuda'):
    """
    Dự đoán nước đi tiếp theo dựa trên chuỗi nước đi đầu vào.

    Parameters:
    - model_path (str): Đường dẫn tới file .pt chứa checkpoint của mô hình.
    - mapping_path (str): Đường dẫn tới file move_mappings.pkl chứa move_to_idx và idx_to_move.
    - input_moves (list): Danh sách các nước đi UCI (ví dụ: ["e2e4", "e7e5", "g1f3"]).
    - max_moves (int): Độ dài tối đa của chuỗi nước đi (phải khớp với tiền xử lý).
    - top_k (int): Số lượng nước đi dự đoán hàng đầu để trả về.
    - device (str): Thiết bị chạy mô hình ('cuda' hoặc 'cpu').

    Returns:
    - top_k_predictions (list): Danh sách top-k nước đi dự đoán (UCI) và xác suất.
    """
    # Kiểm tra thiết bị
    device = torch.device(device if torch.cuda.is_available() else 'cpu')

    # Tải move_to_idx và idx_to_move
    with open(mapping_path, 'rb') as f:
        mappings = pickle.load(f)
        move_to_idx = mappings['move_to_idx']
        idx_to_move = mappings['idx_to_move']

    vocab_size = len(move_to_idx)

    # Tải mô hình
    model = ChessMovePredictor(vocab_size=vocab_size)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # Chuyển đổi chuỗi nước đi thành chỉ số
    if len(input_moves) > max_moves:
        input_moves = input_moves[-max_moves:]  # Lấy max_moves nước đi cuối
    # 0 nếu move không tồn tại
    sequence_idx = [move_to_idx.get(move, 0) for move in input_moves]
    padded_sequence = [0] * (max_moves - len(sequence_idx)
                             ) + sequence_idx  # Padding

    # Chuyển thành tensor
    input_tensor = torch.tensor([padded_sequence], dtype=torch.long).to(device)

    # Dự đoán
    with torch.inference_mode():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)
        top_k_probs, top_k_indices = torch.topk(probabilities, top_k, dim=1)
        top_k_probs = top_k_probs.cpu().numpy()[0]
        top_k_indices = top_k_indices.cpu().numpy()[0]

    # Chuyển chỉ số thành nước đi
    top_k_predictions = [
        (idx_to_move[idx], prob) for idx, prob in zip(top_k_indices, top_k_probs)
    ]

    return top_k_predictions


# Ví dụ sử dụng
if __name__ == "__main__":
    # Đường dẫn tới file mô hình và mappings
    model_path = "Model/ckpt_epoch_9.pt"
    mapping_path = "Model/move_mappings_80_2200.pkl"

    # Chuỗi nước đi đầu vào (ví dụ)
    input_moves = ['e2e4', 'c7c5', 'g1f3', 'd7d6', 'd2d4',
                   'c5d4', 'f3d4', 'g8f6', 'b1c3', 'a7a6', 'f1c4']

    # Gọi hàm inference
    top_k_predictions = inference(
        model_path=model_path,
        mapping_path=mapping_path,
        input_moves=input_moves,
        max_moves=80,
        top_k=1000,
        device='cuda'
    )
    count = 0
    # In kết quả
    print("Top-1 nước đi dự đoán:")
    for move, prob in top_k_predictions:
        count += 1
        print(f"Nước đi: {move}, Xác suất: {prob:.4f}")
        if count == 10:
            break

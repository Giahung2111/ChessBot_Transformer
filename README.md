# Chess Game (Pygame + AI)

A chess game built with **Python**, **Pygame**, and an **AI model** trained with Transformer architecture.  
This project implements a playable chess interface and integrates a trained model to predict the next best move, showcasing both software engineering and AI engineering skills.

---

## 📌 Features
- Interactive **chessboard** rendered with Pygame.
- **Mouse-click handling** for selecting and moving pieces.
- Real-time **AI opponent** powered by a Transformer model.
- Support for **game states**: check, checkmate, stalemate.
- Buttons for **New Game**, **Exit**, and **Auto-play**.

---

## 📂 Project Structure
```
.
├── main.py                  # Entry point of the application
├── chess_game.py            # Game logic and UI with Pygame
├── inference.py             # Model inference and AI integration
├── Training_code.ipynb      # Jupyter notebook for training the AI model
├── Model/
│   ├── ckpt_epoch_14.pt     # Pre-trained model checkpoint
│   └── move_mappings.pkl    # Mapping between chess moves and indices
├── assets/
│   └── chess_pieces/        # Piece images (PNG)
└── README.md                # Documentation file
```

---

## 🚀 Installation & Setup

### 1. Clone this repository
```bash
git clone https://github.com/yourusername/chess-game-pygame-ai.git
cd chess-game-pygame-ai
```

### 2. Create virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate   # On Linux/Mac
venv\Scripts\activate    # On Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

If `requirements.txt` is not available, install manually:
```bash
pip install pygame torch numpy pandas scikit-learn python-chess
```

---

## ▶️ Run the Game
Start the game with:
```bash
python main.py
```

---

## 🎮 How to Play
- You play as **White**, AI plays as **Black**.
- Click a piece to select it, then click a square to move.
- The AI responds with its best predicted move.
- Use **New Game** to reset or **Exit** to quit.

---

## 🛠 Requirements
- Python 3.8+
- Pygame 2.0+
- PyTorch 1.12+
- CUDA-supported GPU (optional, for training)

---

## 🧠 Training the Model

The AI is based on a **Transformer Encoder** trained on professional chess games (Elo > 2200).

### Model Design
- Embedding dimension: 256
- 6 encoder layers, 8 attention heads
- Maximum sequence length: 80 moves
- Output: probability distribution over legal moves

### Training Process
1. **Dataset**: Extracted from Kaggle chess games dataset.  
   - Dataset link: [Chess Games Dataset](https://www.kaggle.com/datasets/arevel/chess-games)
2. **Preprocessing**: Convert PGN to UCI moves, tokenize sequences.
3. **Training**:  
   - Optimizer: Adam, lr=1e-4  
   - Loss: CrossEntropyLoss  
   - Epochs: 15–20  
4. **Evaluation**: Achieved strong **Top-1** and **Top-5** move prediction accuracy.

### Resources
- Training notebook: [Kaggle Notebook](https://www.kaggle.com/code/giapquang/notebook6eb9f0ec08)
- Game UI design: [Canva Design](https://www.canva.com/design/DAGoR1cTuNQ/LnXJYtJqHxYW9jo5_s4Eqw/edit?utm_content=DAGoR1cTuNQ&utm_campaign=designshare&utm_medium=link2&utm_source=sharebutton)
- Pretrained Model: [Pretrained Model](https://drive.google.com/file/d/1IsyA36gvYjEmSv47h5Ciw4uI3srvnwTB/view?usp=sharing)

---

## 🤝 Contribution
Pull requests are welcome! Fork the repo and submit a PR for improvements.

---

## 📜 License
This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.

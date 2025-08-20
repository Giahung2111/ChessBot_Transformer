# chess_game.py
import pygame
import chess
import os
import time
from Model.inference import *


# Model
model_path = "Model/ckpt_epoch_14.pt"
mapping_path = "Model/move_mappings_80_2200.pkl"


# UI Set up
BOARD_SIZE = 8
CELL_SIZE = 80  # Each square size
MARGIN = 20  # Margin around the board for the white edge
BUTTON_WIDTH = 200
BUTTON_HEIGHT = 50
BOARD_X = MARGIN  # X position for the chessboard
BOARD_Y = MARGIN  # Y position for the chessboard
MAX_PIECES = 6

# Colors
LIGHT_SQUARE = (240, 217, 181)  # Light Beige
DARK_SQUARE = (181, 136, 99)
LIGHT_COLOR = (240, 217, 181)
DARK_COLOR = (181, 136, 99)
HIGHLIGHT_COLOR = (193, 247, 150)  # Light Green
ORANGE = (255, 165, 0)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (0, 255, 0)

# Initialize Pygame
pygame.init()

WINDOW_WIDTH = BOARD_SIZE * CELL_SIZE + 250
WINDOW_HEIGHT = BOARD_SIZE * CELL_SIZE + 50
screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
pygame.display.set_caption("Chess")


PIECE_IMAGES = {
    'white_Pawn': pygame.image.load('assets/chess_pieces/w_pawn.png'),
    'white_Rook': pygame.image.load('assets/chess_pieces/w_rook.png'),
    'white_Knight': pygame.image.load('assets/chess_pieces/w_knight.png'),
    'white_Bishop': pygame.image.load('assets/chess_pieces/w_bishop.png'),
    'white_Queen': pygame.image.load('assets/chess_pieces/w_queen.png'),
    'white_King': pygame.image.load('assets/chess_pieces/w_king.png'),
    'black_Pawn': pygame.image.load('assets/chess_pieces/b_pawn.png'),
    'black_Rook': pygame.image.load('assets/chess_pieces/b_rook.png'),
    'black_Knight': pygame.image.load('assets/chess_pieces/b_knight.png'),
    'black_Bishop': pygame.image.load('assets/chess_pieces/b_bishop.png'),
    'black_Queen': pygame.image.load('assets/chess_pieces/b_queen.png'),
    'black_King': pygame.image.load('assets/chess_pieces/b_king.png'),
}

for key in PIECE_IMAGES:
    PIECE_IMAGES[key] = pygame.transform.scale(
        PIECE_IMAGES[key], (CELL_SIZE - 10, CELL_SIZE - 10))


# Mapping chess notation to image names
piece_map = {
    "K": "King",
    "Q": "Queen",
    "R": "Rook",
    "B": "Bishop",
    "N": "Knight",
    "P": "Pawn"
}


def draw_board():
    for row in range(8):
        for col in range(8):
            color = LIGHT_COLOR if (row + col) % 2 == 0 else DARK_COLOR
            pygame.draw.rect(screen, color, (col * CELL_SIZE,
                             row * CELL_SIZE, CELL_SIZE, CELL_SIZE))


def draw_pieces(board):
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece:
            row = 7 - chess.square_rank(square)
            col = chess.square_file(square)
            color = "white" if piece.color == chess.WHITE else "black"
            name = piece.symbol().upper()  # 'P', 'K', etc.
            piece_key = f"{color}_{piece_map[name]}"

            # Blit image to screen
            screen.blit(PIECE_IMAGES[piece_key], (
                col * CELL_SIZE + 10,
                row * CELL_SIZE + 10
            ))


class PygameChess:
    def __init__(self):
        self.board = chess.Board()
        self.from_square = None
        self.to_square = None
        self.font = pygame.font.SysFont("Arial", 24)
        self.button_rects = []
        self.curr_button_Y = 0
        self.list_move = []

    def get_square_from_mouse(self, pos):
        x, y = pos
        col = x // CELL_SIZE
        row = 7 - (y // CELL_SIZE)
        return chess.square(col, row)

    def bot_player(self):
        top_k_predictions = inference(
            model_path=model_path,
            mapping_path=mapping_path,
            input_moves=self.list_move,
            max_moves=80,
            top_k=1000,
            device='cuda'
        )[:30]

        print('Input for Model:', self.list_move)
        print('Predict Move List:', top_k_predictions)

        for move_uci, _ in top_k_predictions:
            print('Check_move:', move_uci)
            try:
                move = chess.Move.from_uci(move_uci)
            except ValueError:
                self.show_popup_message(f"Invalid move format: {move_uci}")
                continue

            if move in self.board.legal_moves:
                print('Legal Move:', move)
                self.board.push(move)
                self.list_move.append(move_uci)
                self.from_square = None
                self.to_square = None
                print(f"Bot played move: {move_uci}")
                break
        else:
            self.show_popup_message("No valid moves found in prediction list.")

    def human_player(self, pos):
        square = self.get_square_from_mouse(pos)
        if self.from_square is None:
            self.from_square = square

        # Chon quan khac cung mau
        elif self.board.piece_at(square) != None and self.board.piece_at(self.from_square) != None and self.board.piece_at(square).color == self.board.piece_at(self.from_square).color:
            self.from_square = square

        # Chon vi tri den
        else:
            self.to_square = square
            move_uci = chess.square_name(
                self.from_square) + chess.square_name(square)

            from_square = self.from_square
            to_square = square

            # Lay quan co tai o from
            piece = self.board.piece_at(from_square)

            # Check turn
            current_color = "White" if self.board.turn == chess.WHITE else "Black"

            is_pawn = piece and piece.piece_type == chess.PAWN
            is_promotion_rank = False
            if piece != None:
                is_promotion_rank = (chess.square_rank(to_square) == 7 and piece.color == chess.WHITE) or \
                                    (chess.square_rank(to_square) ==
                                     0 and piece.color == chess.BLACK)

            if is_pawn and is_promotion_rank:
                promo_piece = self.get_promotion_choice(
                    "white" if piece.color == chess.WHITE else "black")
                move_uci += promo_piece

            # Prevent crashes
            try:
                move = chess.Move.from_uci(move_uci)
            except ValueError:
                self.show_popup_message(
                    f"{current_color} move illegally: {move_uci}")

                self.from_square = None
                return

            if move in self.board.legal_moves:
                self.board.push(move)
                self.list_move += [move_uci]
                print(self.list_move)
                self.from_square = None
                self.to_square = None
                print(f"{current_color} move: {move_uci}")

            else:
                if piece is not None:

                    if piece.color != self.board.turn:
                        msg = f"It's {current_color}'s turn.\nPlease wait for the other player to move"
                    else:
                        msg = f"{current_color} move illegally: {move_uci}"
                else:
                    msg = f"{current_color} move illegally: {move_uci}"
                self.show_popup_message(msg)
                print(msg)
            self.from_square = None

    def stage(self, pos):
        if self.board.turn == chess.WHITE:
            self.human_player(pos)
        else:
            self.bot_player()

    def handle_click(self, pos):
        # Xu li cac nut bam
        for rect, action in self.button_rects:
            if rect.collidepoint(pos):
                action()
                return

        # Bam ben ngoai bang
        if pos[0] >= BOARD_SIZE * CELL_SIZE:
            return

        self.stage(pos)

    def check_board(self):
        current_color = "White" if self.board.turn == chess.WHITE else "Black"
        outcome = self.board.outcome()

        if outcome:
            if outcome.termination == chess.Termination.CHECKMATE:
                winner = "White" if outcome.winner == chess.WHITE else "Black"
                self.show_popup_message(f"Checkmate!\n{winner} wins")
                return  # Stop here since the game is over

        if self.board.is_insufficient_material():
            self.show_popup_message("Draw.\n Insufficient material")
            return

        if self.board.can_claim_draw():
            self.draw_indicator("Player can claim a draw")

        if self.board.is_check():
            self.draw_indicator(
                f"Check!\n{current_color} king is \nunder attack.")

    def draw_buttons(self):
        """Draw only New Game and Exit buttons."""
        button_x = BOARD_SIZE * CELL_SIZE + MARGIN + 20
        button_y = 100
        buttons = [
            ("New Game", self.new_game),
            ("Exit", self.exit_game),
            ('Auto', self.auto_white)
        ]

        self.button_rects = []
        for text, action in buttons:
            rect = pygame.Rect(button_x, button_y, BUTTON_WIDTH, BUTTON_HEIGHT)
            pygame.draw.rect(screen, ORANGE, rect)
            text_surface = self.font.render(text, True, BLACK)
            screen.blit(text_surface, (rect.centerx - text_surface.get_width() // 2,
                                       rect.centery - text_surface.get_height() // 2))
            self.button_rects.append((rect, action))
            button_y += BUTTON_HEIGHT + 20
        self.curr_button_Y = button_y

    def auto_white(self):
        self.bot_player()

    def new_game(self):
        """Reset to new game."""
        self.board.reset()
        self.list_move = []
        self.from_square = None
        print("♟️ New game started.")

    def exit_game(self):
        """Exit the game."""
        print("👋 Exiting game...")
        pygame.quit()
        exit()

    def get_promotion_choice(self, color):
        """Shows popup to choose promotion piece. Returns 'q', 'r', 'b', or 'n'."""
        choices = ['q', 'r', 'b', 'n']
        labels = {'q': 'Queen', 'r': 'Rook', 'b': 'Bishop', 'n': 'Knight'}
        buttons = []

        popup_width = 300
        popup_height = 250
        popup_x = (WINDOW_WIDTH - popup_width) // 2
        popup_y = (WINDOW_HEIGHT - popup_height) // 2
        popup_rect = pygame.Rect(popup_x, popup_y, popup_width, popup_height)

        # Button dimensions and positions
        button_width = 240
        button_height = 40
        spacing = 10
        start_y = popup_y + 50
        font = pygame.font.SysFont("Arial", 22)

        # Create buttons vertically
        for i, choice in enumerate(choices):
            x = popup_x + (popup_width - button_width) // 2
            y = start_y + i * (button_height + spacing)
            rect = pygame.Rect(x, y, button_width, button_height)
            buttons.append((rect, choice))

        # Display menu
        while True:
            screen.fill(WHITE)
            draw_board()
            draw_pieces(self.board)
            self.draw_buttons()

            # Draw popup background
            pygame.draw.rect(screen, (200, 200, 200),
                             popup_rect, border_radius=10)
            title = pygame.font.SysFont("Arial", 24, bold=True).render(
                "Promote to...", True, BLACK)
            screen.blit(
                title, (popup_x + (popup_width - title.get_width()) // 2, popup_y + 10))

            # Draw buttons
            for rect, choice in buttons:
                pygame.draw.rect(screen, ORANGE, rect, border_radius=5)
                text_surface = font.render(labels[choice], True, BLACK)
                screen.blit(text_surface, (rect.x + 10, rect.y + 8))

            pygame.display.flip()

            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    exit()
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    pos = event.pos
                    for rect, choice in buttons:
                        if rect.collidepoint(pos):
                            return choice

    def show_popup_message(self, message):
        """Display a pop-up message"""
        font = pygame.font.SysFont("Arial", 24, bold=True)

        lines = message.split("\n")
        line_height = 32
        padding_x = 40
        padding_y = 40

        # Measure the widest line
        max_text_width = max(font.size(line.strip())[0] for line in lines)
        popup_width = max_text_width + padding_x
        popup_height = len(lines) * line_height + 10

        # Center the popup
        popup_x = (WINDOW_WIDTH - popup_width) // 2
        popup_y = (WINDOW_HEIGHT - popup_height) // 2
        popup_rect = pygame.Rect(popup_x, popup_y, popup_width, popup_height)

        # Redraw background
        screen.fill(WHITE)
        draw_board()
        draw_pieces(self.board)
        self.draw_buttons()
        self.draw_turn_indicator()

        # Draw popup background
        pygame.draw.rect(screen, ORANGE, popup_rect, border_radius=10)

        # Render lines
        for i, line in enumerate(lines):
            text_surface = font.render(line.strip(), True, BLACK)
            text_rect = text_surface.get_rect(center=(
                popup_x + popup_width // 2,
                popup_y + (padding_y // 2) + i * line_height
            ))
            screen.blit(text_surface, text_rect)

        pygame.display.flip()
        pygame.time.delay(500)

    def draw_turn_indicator(self):
        """Draw current player's turn indicator."""
        turn_color = "White" if self.board.turn == chess.WHITE else "Black"
        turn_text = f"Current Turn: {turn_color}"
        text_surface = self.font.render(turn_text, True, BLACK)
        # Adjust position as needed
        screen.blit(text_surface, (BOARD_SIZE * CELL_SIZE + MARGIN + 20, 50))

    def draw_indicator(self, msg):
        """Draw indicator"""
        bold_font = pygame.font.SysFont("Arial", 24, bold=True)
        lines = msg.split("\n")
        line_spacing = 35  # Space between lines
        self.curr_button_Y += 100
        for i, line in enumerate(lines):
            text_surface = bold_font.render(line.strip(), True, ORANGE)
            y = self.curr_button_Y + i * line_spacing
            screen.blit(text_surface, (BOARD_SIZE *
                        CELL_SIZE + MARGIN + 20, y))

        # Update Y for the next block of text (after all lines)
        self.curr_button_Y += len(lines) * line_spacing + 20

    def draw_highlight_square(self, square):
        """Highlight the currently selected square."""
        if square is None:
            return

        col = chess.square_file(square)
        row = 7 - chess.square_rank(square)

        highlight_rect = pygame.Rect(
            col * CELL_SIZE,
            row * CELL_SIZE,
            CELL_SIZE,
            CELL_SIZE
        )
        if self.to_square == square:
            self.to_square = None
        pygame.draw.rect(screen, HIGHLIGHT_COLOR,
                         highlight_rect, width=5)  # outline box
        pygame.time.delay(200)

    def render(self):
        screen.fill(WHITE)
        draw_board()
        draw_pieces(self.board)
        self.draw_highlight_square(self.from_square)
        self.draw_highlight_square(self.to_square)
        self.draw_buttons()
        self.draw_turn_indicator()
        self.check_board()
        pygame.display.flip()

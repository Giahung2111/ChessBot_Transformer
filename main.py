# main.py
from chess_game import PygameChess  

import pygame

def main():
    game = PygameChess()
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                game.exit_game()
            elif event.type == pygame.MOUSEBUTTONDOWN:
                game.handle_click(event.pos)

        game.render()
        pygame.time.Clock().tick(60)

if __name__ == "__main__":
    main()

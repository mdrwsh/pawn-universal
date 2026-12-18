import sys
import os
import argparse
import chess

from pawn.engine import Engine
from pawn.search import SearchEngine
from pawn.model import load

def main():
    parser = argparse.ArgumentParser(description="Pawn UCI Wrapper")
    parser.add_argument("--weights", type=str, default=os.path.join(os.path.dirname(__file__), "weights", "pawn-1m"), help="Path to weights prefix")
    parser.add_argument("--search", type=str, choices=["none", "value1", "mcts"], default="none")
    parser.add_argument("--nodes", type=int, default=256)
    args = parser.parse_args()

    # Load model
    try:
        model = load(args.weights)
    except Exception as e:
        print(f"Error loading model from {args.weights}: {e}", file=sys.stderr)
        sys.exit(1)
        
    if args.search == "none":
        engine = Engine(model)
    else:
        engine = SearchEngine(model, strategy=args.search, nodes=args.nodes)

    board = chess.Board()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
            
        parts = line.split()
        cmd = parts[0]
        
        if cmd == "uci":
            print("id name Pawn")
            print("id author d3xvn")
            # We could output options here if needed
            print("uciok")
            sys.stdout.flush()
            
        elif cmd == "isready":
            print("readyok")
            sys.stdout.flush()
            
        elif cmd == "ucinewgame":
            board = chess.Board()
            if hasattr(engine, "reset"):
                engine.reset()
                
        elif cmd == "position":
            if len(parts) < 2:
                continue
            if parts[1] == "startpos":
                board = chess.Board()
                moves_idx = 2
            elif parts[1] == "fen":
                if len(parts) < 8:
                    continue
                fen = " ".join(parts[2:8])
                board = chess.Board(fen)
                moves_idx = 8
            else:
                continue
                
            if len(parts) > moves_idx and parts[moves_idx] == "moves":
                for move_str in parts[moves_idx + 1:]:
                    try:
                        board.push_uci(move_str)
                    except ValueError:
                        pass # Invalid move
                        
        elif cmd == "go":
            best_moves = engine.best_moves([board])
            if best_moves:
                print(f"bestmove {best_moves[0].uci()}")
            else:
                print("bestmove 0000")
            sys.stdout.flush()
            
        elif cmd == "quit":
            break

if __name__ == "__main__":
    main()

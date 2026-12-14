"""Universal Chess Interface, so the engine can be loaded into GUIs such as
Cute Chess, Arena or Banksia, or matched against other engines.

Run with:  python -m engine.uci
"""
from __future__ import annotations

import sys

from .board import START_FEN, Board
from .search import Searcher

NAME = "PyChess Engine 0.1"


def _parse_position(args: list[str]) -> Board:
    if not args:
        return Board()
    if args[0] == "startpos":
        board, rest = Board(START_FEN), args[1:]
    elif args[0] == "fen":
        end = args.index("moves") if "moves" in args else len(args)
        board, rest = Board(" ".join(args[1:end])), args[end:]
    else:
        raise ValueError("position must be 'startpos' or 'fen ...'")
    if rest and rest[0] == "moves":
        for text in rest[1:]:
            board.push(board.parse_uci(text))
    return board


def _limits(args: list[str], white: bool) -> tuple[float | None, int, int | None]:
    """Turn 'go' arguments into (seconds to think, max depth, max nodes)."""
    opts: dict[str, int] = {}
    i = 0
    while i < len(args):
        if args[i] in ("wtime", "btime", "winc", "binc", "movetime", "depth", "movestogo", "nodes") and i + 1 < len(args):
            opts[args[i]] = int(args[i + 1])
            i += 2
        else:
            i += 1
    depth = opts.get("depth", 64)
    nodes = opts.get("nodes")
    if "movetime" in opts:
        return opts["movetime"] / 1000, depth, nodes
    left = opts.get("wtime" if white else "btime")
    if left is not None:
        inc = opts.get("winc" if white else "binc", 0)
        moves_to_go = opts.get("movestogo", 30)
        budget = left / moves_to_go + inc * 0.8
        return max(0.05, min(budget, left * 0.5) / 1000), depth, nodes
    if "depth" in opts or nodes:
        return None, depth, nodes
    return 5.0, depth, nodes  # 'go infinite' or bare 'go': think a fixed while


def main() -> None:
    board = Board()
    searcher = Searcher()
    out = sys.stdout

    def send(line: str) -> None:
        out.write(line + "\n")
        out.flush()

    for raw in sys.stdin:
        parts = raw.split()
        if not parts:
            continue
        cmd, args = parts[0], parts[1:]
        if cmd == "uci":
            send(f"id name {NAME}")
            send("id author dev121-python")
            send("uciok")
        elif cmd == "isready":
            send("readyok")
        elif cmd == "ucinewgame":
            board, searcher = Board(), Searcher()
        elif cmd == "position":
            try:
                board = _parse_position(args)
            except ValueError as e:
                send(f"info string error: {e}")
        elif cmd == "go":
            movetime, depth, nodes = _limits(args, board.white)

            def info(i):
                score = f"mate {i.mate_in}" if i.mate_in is not None else f"cp {i.score}"
                nps = int(i.nodes / i.time) if i.time > 0 else 0
                pv = " ".join(m.uci() for m in i.pv)
                send(f"info depth {i.depth} score {score} nodes {i.nodes} nps {nps} "
                     f"time {int(i.time * 1000)} pv {pv}")

            result = searcher.search(board, max_depth=depth, movetime=movetime,
                                     max_nodes=nodes, on_info=info)
            send(f"bestmove {result.move.uci() if result.move else '0000'}")
        elif cmd == "d":
            send(str(board))
            send(f"Fen: {board.fen()}")
        elif cmd == "quit":
            break


if __name__ == "__main__":
    main()

"""Web server: serves the board UI and a small JSON API around the engine.

Run with:  python server.py   then open http://localhost:8000

The server keeps no game state. The browser sends the starting FEN and the
list of moves played so far with every request; the server replays them,
which also validates every move.

API (all POST, JSON in and out):
  /api/state  {fen?, moves}            -> position info (legal moves, status, SAN history)
  /api/move   {fen?, moves, level}     -> engine's reply move + new position info
"""
from __future__ import annotations

import json
import os
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from engine.board import START_FEN, Board, square_name
from engine.search import Searcher

WEB_DIR = Path(__file__).parent / "web"

# Difficulty: (max depth, seconds to think)
LEVELS = {
    "easy": (1, 0.2),
    "medium": (5, 1.0),
    "hard": (64, 2.0),
    "max": (64, 5.0),
}


def replay(fen: str | None, moves: list[str]) -> tuple[Board, list[str]]:
    board = Board(fen or START_FEN)
    sans = []
    for text in moves:
        m = board.parse_uci(text)
        sans.append(board.san(m))
        board.push(m)
    return board, sans


def describe(board: Board, sans: list[str]) -> dict:
    outcome = board.outcome()
    last = board.history[-1][0] if board.history else None
    return {
        "fen": board.fen(),
        "turn": "w" if board.white else "b",
        "legal": [m.uci() for m in board.legal_moves()],
        "san": sans,
        "check": board.in_check(),
        "lastMove": [square_name(last.frm), square_name(last.to)] if last else None,
        "over": outcome is not None,
        "result": outcome[0] if outcome else None,
        "reason": outcome[1] if outcome else None,
    }


def engine_move(payload: dict) -> dict:
    board, sans = replay(payload.get("fen"), payload.get("moves", []))
    if board.outcome():
        raise ValueError("game is already over")
    depth, movetime = LEVELS.get(payload.get("level", "medium"), LEVELS["medium"])
    result = Searcher().search(board, max_depth=depth, movetime=movetime)
    move = result.move
    san = board.san(move)
    board.push(move)
    sans.append(san)
    # Report the score from White's point of view, as chess GUIs do.
    sign = 1 if board.white is False else -1
    return {
        "move": move.uci(),
        "moveSan": san,
        "score": result.score * sign,
        "mateIn": result.mate_in * sign if result.mate_in is not None else None,
        "depth": result.depth,
        "nodes": result.nodes,
        "time": round(result.time, 2),
        "pv": [m.uci() for m in result.pv],
        "state": describe(board, sans),
    }


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > 1_000_000:
                raise ValueError("request too large")
            payload = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/api/state":
                body = describe(*replay(payload.get("fen"), payload.get("moves", [])))
            elif self.path == "/api/move":
                body = engine_move(payload)
            else:
                self.send_error(404)
                return
            self._json(200, body)
        except (ValueError, KeyError, TypeError) as e:
            self._json(400, {"error": str(e)})

    def _json(self, status: int, body: dict):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        if "/api/" in (args[0] if args else ""):
            sys.stderr.write("%s\n" % (fmt % args))


def main():
    port = int(os.environ.get("PORT", sys.argv[1] if len(sys.argv) > 1 else 8000))
    host = os.environ.get("HOST", "127.0.0.1")  # set HOST=0.0.0.0 to expose on your network
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Chess server running on http://localhost:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

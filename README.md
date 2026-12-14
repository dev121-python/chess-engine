# Chess Engine + Web UI

A chess engine written from scratch in pure Python (no chess libraries), with a
browser board for playing against it. It also speaks UCI, so you can load it
into chess GUIs.

## Run it

Needs Python 3.10+ and nothing else.

```bash
python server.py          # then open http://localhost:8000
```

To play in a chess GUI (Cute Chess, Arena, Banksia…), add an engine whose
command is `python -m engine.uci`, run from this folder.

## Tests

```bash
python -m pytest
```

The perft tests count every legal move sequence to a fixed depth from six
standard positions and compare against known totals. That catches any rules
bug: castling, en passant, promotion, pins, checks.

## How it works

| File | What it does |
|---|---|
| `engine/board.py` | 10x12 mailbox board, FEN, move generation, make/unmake, Zobrist hashing, SAN, game-end rules |
| `engine/evaluate.py` | Material + piece-square tables, king table tapered from middlegame to endgame, bishop pair |
| `engine/search.py` | Iterative deepening, alpha-beta negamax, PVS, transposition table, null-move pruning, check extension, quiescence search, MVV-LVA / killer / history move ordering |
| `engine/uci.py` | UCI protocol |
| `server.py` | Stateless JSON API around the engine, and the static web UI |
| `web/` | Board UI: click or drag to move, promotion picker, undo, flip, eval bar, move list |

Speed is roughly 80–100k nodes/second, which reaches depth 6–7 from the
opening position in a couple of seconds.

## Difficulty levels

| Level | Search limit |
|---|---|
| Easy | 1 ply + captures |
| Medium | 5 plies, at most 1 s |
| Hard | 2 s |
| Max | 5 s |

## Ideas for next steps

- Opening book
- Better evaluation: pawn structure, mobility, king safety, passed pawns
- Late move reductions and aspiration windows in search
- Pondering and `stop` support in UCI
- Measure strength: self-play matches between versions (SPRT), or vs Stockfish at fixed levels
- Load a FEN / PGN in the UI; export the game as PGN

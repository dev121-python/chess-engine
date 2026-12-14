// Browser side: draws the board and handles input. All chess rules live in
// the Python engine; the browser asks the server which moves are legal.

const GLYPH = { k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" };
const VS = "︎"; // ask for the text (not emoji) form of the glyph
const FILES = "abcdefgh";
const LEVEL_NAME = { easy: "Easy", medium: "Medium", hard: "Hard", max: "Max" };
const REASON_TEXT = {
  "stalemate": "Draw by stalemate",
  "insufficient material": "Draw by insufficient material",
  "fifty-move rule": "Draw by the fifty-move rule",
  "threefold repetition": "Draw by threefold repetition",
};

const $ = (id) => document.getElementById(id);

const game = {
  moves: [],          // UCI moves played since the start position
  view: null,         // latest position info from the server
  player: "w",        // colour the human plays
  orientation: "w",   // colour shown at the bottom
  level: "medium",
  selected: null,     // square name of the selected piece
  thinking: false,
  token: 0,           // bumps on new game / undo, so stale engine replies are dropped
  evalWhite: 0,
  mateIn: null,
};

// ------------------------------------------------------------------ server

async function api(path, body) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

async function refresh() {
  game.view = await api("/api/state", { moves: game.moves });
  render();
}

async function engineMove() {
  const token = game.token;
  game.thinking = true;
  render();
  try {
    const res = await api("/api/move", { moves: game.moves, level: game.level });
    if (token !== game.token) return; // game changed while the engine was thinking
    game.moves.push(res.move);
    game.view = res.state;
    game.evalWhite = res.score;
    game.mateIn = res.mateIn;
    $("engine-info").innerHTML =
      `Played <b>${res.moveSan}</b> · depth <b>${res.depth}</b> · ` +
      `${res.nodes.toLocaleString()} nodes in ${res.time}s<br>` +
      `Expects: ${res.pv.join(" ") || "—"}`;
  } catch (e) {
    if (token === game.token) $("status").textContent = "Engine error: " + e.message;
  } finally {
    if (token === game.token) {
      game.thinking = false;
      render();
    }
  }
}

function engineTurn() {
  const v = game.view;
  return v && !v.over && v.turn !== game.player;
}

async function play(uci) {
  game.selected = null;
  game.moves.push(uci);
  try {
    await refresh();
  } catch (e) {
    game.moves.pop();
    await refresh();
    return;
  }
  if (engineTurn()) engineMove();
}

// ---------------------------------------------------------------- controls

async function newGame() {
  game.token++;
  game.thinking = false;
  const choice = $("color").value;
  game.player = choice === "r" ? (Math.random() < 0.5 ? "w" : "b") : choice;
  game.orientation = game.player;
  game.level = $("level").value;
  game.moves = [];
  game.selected = null;
  game.evalWhite = 0;
  game.mateIn = null;
  $("engine-info").textContent = "Waiting for the first engine move.";
  await refresh();
  if (engineTurn()) engineMove();
}

async function undo() {
  if (game.thinking && game.moves.length === 0) return;
  game.token++;
  game.thinking = false;
  // Take back the engine's reply and your move, landing on your turn.
  if (game.moves.length) game.moves.pop();
  const playerToMove = () => (game.moves.length % 2 === 0 ? "w" : "b") === game.player;
  while (game.moves.length && !playerToMove()) game.moves.pop();
  game.selected = null;
  await refresh();
  if (engineTurn()) engineMove();
}

$("new-game").onclick = newGame;
$("undo").onclick = undo;
$("flip").onclick = () => {
  game.orientation = game.orientation === "w" ? "b" : "w";
  render();
};
$("level").onchange = () => {
  game.level = $("level").value;
  render();
};

// --------------------------------------------------------------- rendering

function parseFen(fen) {
  const pieces = {};
  fen.split(" ")[0].split("/").forEach((row, i) => {
    let f = 0;
    for (const ch of row) {
      if (/\d/.test(ch)) f += +ch;
      else pieces[FILES[f++] + (8 - i)] = ch;
    }
  });
  return pieces;
}

function pieceEl(ch) {
  const el = document.createElement("span");
  const white = ch === ch.toUpperCase();
  el.className = "piece " + (white ? "w" : "b");
  el.textContent = GLYPH[ch.toLowerCase()] + VS;
  return el;
}

function squareOrder() {
  const ranks = game.orientation === "w" ? [8, 7, 6, 5, 4, 3, 2, 1] : [1, 2, 3, 4, 5, 6, 7, 8];
  const files = game.orientation === "w" ? FILES.split("") : FILES.split("").reverse();
  return ranks.flatMap((r) => files.map((f) => f + r));
}

function targetsFrom(sq) {
  if (!sq || !game.view) return new Set();
  return new Set(game.view.legal.filter((m) => m.startsWith(sq)).map((m) => m.slice(2, 4)));
}

function render() {
  const v = game.view;
  if (!v) return;
  const pieces = parseFen(v.fen);
  const targets = targetsFrom(game.selected);
  const kingInCheck = v.check
    ? Object.keys(pieces).find((s) => pieces[s] === (v.turn === "w" ? "K" : "k"))
    : null;
  const order = squareOrder();

  const board = $("board");
  board.replaceChildren();
  order.forEach((sq, i) => {
    const file = FILES.indexOf(sq[0]);
    const rank = +sq[1];
    const el = document.createElement("div");
    el.className = "sq " + ((file + rank) % 2 === 0 ? "light" : "dark");
    el.dataset.sq = sq;
    if (v.lastMove && v.lastMove.includes(sq)) el.classList.add("last");
    if (sq === game.selected) el.classList.add("selected");
    if (sq === kingInCheck) el.classList.add("check");
    if (targets.has(sq)) {
      el.classList.add("target");
      if (pieces[sq]) el.classList.add("capture");
    }
    if (i % 8 === 0) el.append(coord("rank", rank));
    if (i >= 56) el.append(coord("file", sq[0]));
    if (pieces[sq]) el.append(pieceEl(pieces[sq]));
    board.append(el);
  });

  renderStatus();
  renderMoves();
  renderEval();
  document.querySelector(".board-wrap").classList.toggle("flipped", game.orientation === "b");
  const engineLabel = `Engine · ${LEVEL_NAME[game.level]}`;
  const bottomIsPlayer = game.orientation === game.player;
  $("top-tag").textContent = bottomIsPlayer ? engineLabel : "You";
  $("bottom-tag").textContent = bottomIsPlayer ? "You" : engineLabel;
  $("fen").value = v.fen;
  $("undo").disabled = game.moves.length === 0 || (game.player === "b" && game.moves.length <= 1);
}

function coord(kind, text) {
  const el = document.createElement("span");
  el.className = "coord " + kind;
  el.textContent = text;
  return el;
}

function renderStatus() {
  const v = game.view;
  const el = $("status");
  el.classList.toggle("over", v.over);
  if (v.over) {
    if (v.reason === "checkmate") {
      const winner = v.result === "1-0" ? "w" : "b";
      el.textContent = `Checkmate. ${winner === game.player ? "You win!" : "The engine wins."}`;
    } else {
      el.textContent = REASON_TEXT[v.reason] || "Draw";
    }
  } else if (game.thinking) {
    el.textContent = "Engine is thinking…";
  } else {
    el.textContent = v.turn === game.player ? "Your move" : "Engine to move";
    if (v.check) el.textContent += " · Check!";
  }
}

function renderMoves() {
  const list = $("moves");
  list.replaceChildren();
  const san = game.view.san;
  for (let i = 0; i < san.length; i += 2) {
    const li = document.createElement("li");
    [san[i], san[i + 1]].forEach((m, j) => {
      if (m === undefined) return;
      const span = document.createElement("span");
      span.textContent = m;
      if (i + j === san.length - 1) span.className = "latest";
      li.append(span);
    });
    list.append(li);
  }
  list.scrollTop = list.scrollHeight;
}

function renderEval() {
  let pct, text;
  if (game.mateIn !== null && game.mateIn !== undefined) {
    pct = game.mateIn > 0 ? 100 : 0;
    text = "M" + Math.abs(game.mateIn);
  } else {
    const cp = game.evalWhite;
    pct = 50 + 50 * (2 / (1 + Math.exp(-cp / 250)) - 1);
    text = (cp >= 0 ? "+" : "") + (cp / 100).toFixed(1);
  }
  if (game.view.over && game.view.reason !== "checkmate") {
    pct = 50;
    text = "½";
  }
  $("eval-fill").style.height = pct + "%";
  $("eval-text").textContent = text;
  $("eval-text").className = "eval-text " + (pct >= 50 ? "white-ahead" : "black-ahead");
}

// ------------------------------------------------------------------- input

function canMove() {
  const v = game.view;
  return v && !v.over && !game.thinking && v.turn === game.player;
}

function ownPieceAt(sq) {
  const ch = parseFen(game.view.fen)[sq];
  if (!ch) return false;
  return (ch === ch.toUpperCase() ? "w" : "b") === game.player;
}

function attemptMove(from, to) {
  const options = game.view.legal.filter((m) => m.startsWith(from + to));
  if (options.length === 0) return false;
  if (options.length === 1) play(options[0]);
  else askPromotion(from, to);
  return true;
}

function askPromotion(from, to) {
  const box = $("promo");
  box.replaceChildren();
  const sqEl = document.querySelector(`.sq[data-sq="${to}"]`);
  const boardRect = $("board").getBoundingClientRect();
  const wrapRect = document.querySelector(".board-wrap").getBoundingClientRect();
  const r = sqEl.getBoundingClientRect();
  box.style.left = r.left - wrapRect.left + "px";
  const atTop = r.top - boardRect.top < boardRect.height / 2;
  box.style.top = atTop ? r.top - wrapRect.top + "px" : "";
  box.style.bottom = atTop ? "" : wrapRect.bottom - r.bottom + "px";
  box.style.flexDirection = atTop ? "column" : "column-reverse";
  for (const p of "qrbn") {
    const btn = document.createElement("button");
    btn.append(pieceEl(game.player === "w" ? p.toUpperCase() : p));
    btn.onclick = () => {
      box.hidden = true;
      play(from + to + p);
    };
    box.append(btn);
  }
  box.hidden = false;
}

// Click-to-move and drag-and-drop share one set of pointer handlers.
let drag = null;

$("board").addEventListener("pointerdown", (e) => {
  const sqEl = e.target.closest(".sq");
  if (!sqEl || !canMove() || !$("promo").hidden) return;
  const sq = sqEl.dataset.sq;

  if (game.selected && game.selected !== sq && attemptMove(game.selected, sq)) return;

  if (ownPieceAt(sq)) {
    game.selected = sq;
    render();
    const origin = document.querySelector(`.sq[data-sq="${sq}"]`);
    drag = { from: sq, origin, ghost: null, x: e.clientX, y: e.clientY };
    $("board").setPointerCapture(e.pointerId);
  } else {
    game.selected = null;
    render();
  }
});

$("board").addEventListener("pointermove", (e) => {
  if (!drag) return;
  if (!drag.ghost) {
    if (Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < 4) return;
    const piece = drag.origin.querySelector(".piece");
    drag.ghost = piece.cloneNode(true);
    drag.ghost.classList.add("dragging");
    document.body.append(drag.ghost);
    drag.origin.classList.add("drag-origin");
  }
  drag.ghost.style.left = e.clientX + "px";
  drag.ghost.style.top = e.clientY + "px";
});

$("board").addEventListener("pointerup", (e) => {
  if (!drag) return;
  const { from, ghost, origin } = drag;
  drag = null;
  if (!ghost) return; // plain click: keep the piece selected
  ghost.remove();
  origin.classList.remove("drag-origin");
  const under = document.elementFromPoint(e.clientX, e.clientY);
  const sqEl = under && under.closest(".sq");
  if (sqEl && sqEl.dataset.sq !== from && attemptMove(from, sqEl.dataset.sq)) return;
  render();
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    $("promo").hidden = true;
    game.selected = null;
    render();
  }
});

newGame();

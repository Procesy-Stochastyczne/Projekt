"""
Animacja Double Q-learningu: ludzik uczy się dochodzić do celu w labiryncie z bagnem.

Środowisko (gridworld):
  - S = start, G = cel (+10, koniec epizodu), # = ściana, ~ = bagno
  - ruchy: góra / dół / lewo / prawo (wejście w ścianę = stoi w miejscu)
  - zwykłe pole: nagroda -1
  - bagno: nagroda LOSOWA, +10 albo -15 (po 50%), średnio -2.5
    -> bagno kusi, bo czasem daje dużo, ale średnio jest gorsze niż zwykłe pole.
       Droga przez bagno jest krótsza, droga dookoła dłuższa, ale lepsza.

Double Q-learning trzyma DWIE tablice Q_A i Q_B.
  - akcję wybieramy epsilon-zachłannie wg Q_A + Q_B
  - w każdym kroku rzucamy monetą, którą tablicę poprawić, np. Q_A:
        a* = argmax_a Q_A(s', a)                        (Q_A WYBIERA akcję)
        Q_A(s,a) += α [ r + γ Q_B(s', a*) - Q_A(s,a) ]  (Q_B ją OCENIA)
    Dzięki temu jedna szczęśliwa nagroda z bagna nie jest od razu
    "wzmacniana" przez max, jak w zwykłym Q-learningu.

Uruchomienie:
  python double_q_grid.py           # zapisuje double_q_grid.gif
  python double_q_grid.py --show    # okno zamiast pliku
"""

import argparse
import math
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Rectangle

# ---------------- środowisko ----------------
MAZE = [
    ".....#~~G",
    ".##..#~#.",
    ".#.....#.",
    ".#.###...",
    "...#...#.",
    "S..#.#...",
]
NR, NC = len(MAZE), len(MAZE[0])
WALL = np.array([[ch == "#" for ch in row] for row in MAZE])
SWAMP = np.array([[ch == "~" for ch in row] for row in MAZE])
START = next((r, c) for r in range(NR) for c in range(NC) if MAZE[r][c] == "S")
GOAL = next((r, c) for r in range(NR) for c in range(NC) if MAZE[r][c] == "G")

MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]          # góra, dół, lewo, prawo
MOVE_NAMES = ["↑", "↓", "←", "→"]
GOAL_REWARD = 10.0
STEP_REWARD = -1.0
SWAMP_HI, SWAMP_LO = 10.0, -15.0                    # nagrody w bagnie (po 50%)

# ---------------- uczenie ----------------
ALPHA, GAMMA, EPS = 0.1, 0.95, 0.1
N_EPISODES = 300
MAX_STEPS = 3000
SEED = 7

# epizody pokazywane w animacji (numeracja od 1); None = dobierz automatycznie
SHOW_EPISODES = None
MAX_FRAMES_PER_EP = 70      # dłuższe epizody są przyspieszane
SUBSTEPS = 4                # klatki pośrednie na jeden ruch (płynny chód)
PAUSE = 12                  # klatki pauzy na końcu epizodu
SMOOTH = 10                 # okno średniej kroczącej na wykresach


def step(s, a, rng):
    r, c = s
    dr, dc = MOVES[a]
    nr, nc = r + dr, c + dc
    if not (0 <= nr < NR and 0 <= nc < NC) or WALL[nr, nc]:
        nr, nc = r, c
    s2 = (nr, nc)
    if s2 == GOAL:
        return s2, GOAL_REWARD, True
    if SWAMP[s2]:
        return s2, SWAMP_HI if rng.random() < 0.5 else SWAMP_LO, False
    return s2, STEP_REWARD, False


def argmax_random(q, rng):
    return rng.choice(np.flatnonzero(q == q.max()))


def train(seed=SEED, record=None):
    """Trenuje Double Q. Zwraca długości epizodów, liczbę wejść w bagno
    i szczegółowy zapis epizodów z `record`."""
    rng = np.random.default_rng(seed)
    QA = np.zeros((NR, NC, 4))
    QB = np.zeros((NR, NC, 4))
    record = set(record or [])
    lengths, swamps, recorded = [], [], {}

    for ep in range(1, N_EPISODES + 1):
        s = START
        n_sw = 0
        rec = dict(pos=[s], acts=[], rews=[], upd=[], QA=[QA.copy()], QB=[QB.copy()])
        for t in range(MAX_STEPS):
            q = QA[s] + QB[s]
            a = rng.integers(4) if rng.random() < EPS else argmax_random(q, rng)
            s2, r, done = step(s, a, rng)
            n_sw += SWAMP[s2]

            # --- rzut monetą: którą tablicę aktualizujemy ---
            if rng.random() < 0.5:
                upd, other, name = QA, QB, "A"
            else:
                upd, other, name = QB, QA, "B"
            if done:
                target = r
            else:
                a_star = argmax_random(upd[s2], rng)          # upd wybiera
                target = r + GAMMA * other[s2][a_star]        # other ocenia
            upd[s][a] += ALPHA * (target - upd[s][a])

            if ep in record:
                rec["pos"].append(s2)
                rec["acts"].append(a)
                rec["rews"].append(r)
                rec["upd"].append(name)
                rec["QA"].append(QA.copy())
                rec["QB"].append(QB.copy())
            s = s2
            if done:
                break
        lengths.append(t + 1)
        swamps.append(n_sw)
        if ep in record:
            recorded[ep] = rec
    return np.array(lengths), np.array(swamps), recorded


def pick_episodes(lengths, swamps):
    """Dobiera epizody do pokazania: początek (błądzenie), wczesne wejścia w bagno,
    a na końcu epizody, w których ludzik obchodzi bagno najkrótszą bezpieczną drogą."""
    eps = [1]
    # dwa najkrótsze epizody z wejściem w bagno (wśród pierwszych 100)
    swamp_eps = sorted((e for e in range(2, 101) if swamps[e - 1] > 0), key=lambda e: lengths[e - 1])
    eps += swamp_eps[:2]
    # pierwszy "czysty" epizod po 100 i ostatni czysty epizod najkrótszą bezpieczną drogą
    mid = [e for e in range(101, 200) if swamps[e - 1] == 0]
    if mid:
        eps.append(mid[0])
    late = [e for e in range(200, N_EPISODES + 1)
            if swamps[e - 1] == 0 and lengths[e - 1] == safe_path_len()]
    eps.append(late[-1] if late else N_EPISODES)
    return sorted(set(eps))


# ---------------- plan klatek ----------------
def build_frames(recorded, show):
    """Lista klatek: (epizod, indeks_ruchu, t w [0,1], przyspieszenie; 0 = pauza)."""
    frames = []
    for ep in show:
        n = len(recorded[ep]["acts"])
        sub = SUBSTEPS if n <= 30 else (2 if n <= 60 else 1)   # krótkie epizody: płynny chód
        if sub > 1:
            for k in range(n):
                for j in range(1, sub + 1):
                    frames.append((ep, k, j / sub, 1))
        else:
            stride = math.ceil(n / MAX_FRAMES_PER_EP)
            for k in range(0, n, stride):
                frames.append((ep, k, 1.0, stride))
        for _ in range(PAUSE):
            frames.append((ep, n - 1, 1.0, 0))
    return frames


# ---------------- rysowanie ----------------
def cell_xy(rc):
    r, c = rc
    return c + 0.5, NR - r - 0.5


class StickFigure:
    def __init__(self, ax, color="#222222", size=0.75):
        self.s = size
        self.color = color
        kw = dict(color=color, lw=3, solid_capstyle="round", zorder=10)
        self.head = Circle((0, 0), 0.11 * size, fc="#ffd7a8", ec=color, lw=2.5, zorder=11)
        ax.add_patch(self.head)
        self.body, = ax.plot([], [], **kw)
        self.arms, = ax.plot([], [], **kw)
        self.leg1, = ax.plot([], [], **kw)
        self.leg2, = ax.plot([], [], **kw)

    def set(self, x, y, phase, happy=False, sink=0.0):
        """sink in [0,1]: jak głęboko ludzik zapadł się w bagno (krótsze, brązowe nogi)."""
        s = self.s
        y = y - 0.12 * s * sink
        sw = 0.13 * s * math.sin(phase) * (1 - 0.7 * sink)
        leg_len = 0.28 * (1 - 0.6 * sink)
        self.head.center = (x, y + 0.27 * s)
        self.body.set_data([x, x], [y + 0.16 * s, y - 0.08 * s])
        if happy:   # ręce w górze po dojściu do celu
            self.arms.set_data([x - 0.17 * s, x, x + 0.17 * s], [y + 0.3 * s, y + 0.1 * s, y + 0.3 * s])
        elif sink > 0:   # ręce rozłożone dla równowagi
            self.arms.set_data([x - 0.2 * s, x, x + 0.2 * s], [y + 0.14 * s, y + 0.1 * s, y + 0.14 * s])
        else:
            self.arms.set_data([x - 0.15 * s, x, x + 0.15 * s],
                               [y - 0.02 * s + sw * 0.5, y + 0.1 * s, y - 0.02 * s - sw * 0.5])
        foot_y = y - (0.08 + leg_len) * s
        self.leg1.set_data([x, x + sw], [y - 0.08 * s, foot_y])
        self.leg2.set_data([x, x - sw], [y - 0.08 * s, foot_y])
        legc = "#5a3a1a" if sink > 0 else self.color
        self.leg1.set_color(legc)
        self.leg2.set_color(legc)


def value_map(Q):
    V = Q.max(axis=2).copy()
    V[WALL] = np.nan
    return V


def draw_swamp(ax, alpha=0.75, bubbles=True):
    rng = np.random.default_rng(1)
    for r in range(NR):
        for c in range(NC):
            if SWAMP[r, c]:
                ax.add_patch(Rectangle((c, NR - r - 1), 1, 1, fc="#6b4f2a", alpha=alpha, ec="none", zorder=2))
                if bubbles:
                    bx = c + rng.uniform(0.15, 0.85, 6)
                    by = NR - r - 1 + rng.uniform(0.15, 0.85, 6)
                    ax.scatter(bx, by, s=rng.uniform(10, 45, 6), fc="#8fae5a", ec="#3d5a1e",
                               alpha=0.8, zorder=3)


def moving_avg(x, w):
    out = np.empty(len(x))
    for i in range(len(x)):
        out[i] = x[max(0, i - w + 1): i + 1].mean()
    return out


def make_animation(lengths, swamps, recorded, show_eps, out="double_q_grid.gif", show=False):
    frames = build_frames(recorded, show_eps)
    vmin, vmax = -10, 10
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#3b3b3b")

    fig = plt.figure(figsize=(14, 8.2))
    gs = fig.add_gridspec(3, 3, width_ratios=[2.2, 1, 1], height_ratios=[1, 1, 1.25],
                          wspace=0.25, hspace=0.55, left=0.03, right=0.97, top=0.86, bottom=0.09)
    ax = fig.add_subplot(gs[:, 0])
    ax_len = fig.add_subplot(gs[0, 1:])
    ax_sw = fig.add_subplot(gs[1, 1:])
    ax_qa = fig.add_subplot(gs[2, 1])
    ax_qb = fig.add_subplot(gs[2, 2])

    fig.suptitle("Double Q-learning: ludzik szuka drogi do celu i uczy się omijać bagno",
                 fontsize=15, fontweight="bold")
    formula = fig.text(0.5, 0.925, "", ha="center", fontsize=11, family="monospace")

    # --- główna plansza ---
    ext = (0, NC, 0, NR)
    first = recorded[show_eps[0]]
    V0 = value_map((first["QA"][0] + first["QB"][0]) / 2)
    im = ax.imshow(V0, cmap=cmap, vmin=vmin, vmax=vmax, extent=ext, origin="upper", alpha=0.55)
    draw_swamp(ax)
    for r in range(NR + 1):
        ax.axhline(r, color="white", lw=1)
    for c in range(NC + 1):
        ax.axvline(c, color="white", lw=1)
    gx, gy = cell_xy(GOAL)
    ax.plot(gx, gy, marker="*", ms=34, color="gold", mec="black", zorder=5)
    sx, sy = cell_xy(START)
    ax.text(sx - 0.42, sy + 0.32, "S", fontsize=12, fontweight="bold", zorder=6)
    ax.set_xlim(0, NC)
    ax.set_ylim(0, NR)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_title("tło: max (Q_A+Q_B)/2,   strzałki: polityka zachłanna\n"
                 f"zwykłe pole: {STEP_REWARD:+.0f},   bagno: {SWAMP_HI:+.0f} albo {SWAMP_LO:+.0f} "
                 f"(średnio {(SWAMP_HI + SWAMP_LO) / 2:+.1f}),   cel: {GOAL_REWARD:+.0f}", fontsize=10)

    open_cells = [(r, c) for r in range(NR) for c in range(NC) if not WALL[r, c] and (r, c) != GOAL]
    ox = np.array([cell_xy(rc)[0] for rc in open_cells])
    oy = np.array([cell_xy(rc)[1] for rc in open_cells])
    quiv = ax.quiver(ox, oy, np.zeros(len(ox)), np.zeros(len(ox)), color="#1f3b73",
                     scale=1, scale_units="xy", angles="xy", width=0.006, alpha=0.7, zorder=4)
    trail, = ax.plot([], [], color="#1f3b73", lw=2, alpha=0.35, zorder=7)
    hero = StickFigure(ax)
    popup = ax.text(0, 0, "", ha="center", va="bottom", fontsize=15, fontweight="bold", zorder=12,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    status = ax.text(0.0, -0.04, "", transform=ax.transAxes, va="top", fontsize=11)

    # --- długość epizodów ---
    x = np.arange(1, N_EPISODES + 1)
    len_s = moving_avg(lengths, SMOOTH)
    ax_len.plot(x, len_s, color="#cccccc", lw=1.5)
    len_line, = ax_len.plot([], [], color="#00798c", lw=2)
    len_dot, = ax_len.plot([], [], "o", color="#00798c", ms=8)
    ax_len.set_yscale("log")
    ax_len.set_xlim(1, N_EPISODES)
    ax_len.set_ylabel("kroki do celu")
    ax_len.grid(alpha=0.3, which="both")
    safe = safe_path_len()
    ax_len.axhline(safe, ls="--", color="black", lw=1)
    ax_len.text(N_EPISODES, safe * 1.08, f"najkrótsza droga bez bagna = {safe}",
                ha="right", va="bottom", fontsize=9)
    ax_len.set_title(f"Jak szybko ludzik dochodzi do celu (średnia z {SMOOTH} epizodów)", fontsize=10)

    # --- wejścia w bagno ---
    sw_s = moving_avg(swamps.astype(float), SMOOTH)
    ax_sw.plot(x, sw_s, color="#cccccc", lw=1.5)
    sw_line, = ax_sw.plot([], [], color="#6b4f2a", lw=2)
    sw_dot, = ax_sw.plot([], [], "o", color="#6b4f2a", ms=8)
    ax_sw.set_xlim(1, N_EPISODES)
    ax_sw.set_ylim(0, max(1.0, sw_s.max() * 1.1))
    ax_sw.set_xlabel("epizod")
    ax_sw.set_ylabel("wejścia w bagno")
    ax_sw.grid(alpha=0.3)
    ax_sw.set_title(f"Ile razy w epizodzie wszedł w bagno (średnia z {SMOOTH} epizodów)", fontsize=10)

    # --- dwie tablice Q ---
    def mini(axm, title):
        imm = axm.imshow(V0, cmap=cmap, vmin=vmin, vmax=vmax, extent=ext, origin="upper")
        draw_swamp(axm, alpha=0.0, bubbles=False)
        for r in range(NR):
            for c in range(NC):
                if SWAMP[r, c]:
                    axm.add_patch(Rectangle((c, NR - r - 1), 1, 1, fill=False, ec="#6b4f2a",
                                            lw=1.5, hatch="///", zorder=4))
        axm.set_xticks([])
        axm.set_yticks([])
        axm.set_xlim(0, NC)
        axm.set_ylim(0, NR)
        axm.set_title(title, fontsize=11)
        box = Rectangle((0, 0), 1, 1, fill=False, ec="#0033cc", lw=3, visible=False, zorder=5)
        axm.add_patch(box)
        return imm, box

    im_a, box_a = mini(ax_qa, "max Q_A")
    im_b, box_b = mini(ax_qb, "max Q_B")
    coin = fig.text(0.785, 0.025, "", ha="center", fontsize=11, fontweight="bold")

    def update(i):
        ep, k, t, speed = frames[i]
        rec = recorded[ep]
        n = len(rec["acts"])
        p0, p1 = rec["pos"][k], rec["pos"][k + 1]
        (x0, y0), (x1, y1) = cell_xy(p0), cell_xy(p1)
        xf, yf = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
        done_ep = speed == 0
        # zapadanie się w bagno: rośnie w trakcie wchodzenia na pole bagna
        cur = p1 if (t >= 0.5 or done_ep) else p0
        sink = 0.0
        if SWAMP[cur]:
            sink = 1.0 if cur == p0 and cur != p1 else min(1.0, 0.4 + t)
        hero.set(xf, yf, phase=(i * 1.6) if not done_ep else 0.0,
                 happy=done_ep and p1 == GOAL, sink=sink)

        pts = [cell_xy(p) for p in rec["pos"][: k + 1]] + [(xf, yf)]
        trail.set_data([p[0] for p in pts], [p[1] for p in pts])

        # dymek z nagrodą z bagna
        r_k = rec["rews"][k]
        if SWAMP[p1] and not done_ep and t >= 0.5:
            popup.set_text(f"{r_k:+.0f}")
            popup.set_color("#1a7f37" if r_k > 0 else "#c62828")
            popup.set_position((xf, yf + 0.42))
        else:
            popup.set_text("")

        QA, QB = rec["QA"][k + 1], rec["QB"][k + 1]
        Q = (QA + QB) / 2
        im.set_data(value_map(Q))
        best = Q.argmax(axis=2)
        visited = np.abs(Q).sum(axis=2) > 0
        U, Vv = [], []
        for (r, c) in open_cells:
            if visited[r, c]:
                dr, dc = MOVES[best[r, c]]
                U.append(0.32 * dc)
                Vv.append(-0.32 * dr)
            else:
                U.append(0.0)
                Vv.append(0.0)
        quiv.set_UVC(U, Vv)

        im_a.set_data(value_map(QA))
        im_b.set_data(value_map(QB))
        who = rec["upd"][k]
        r0, c0 = p0
        for box, name, axm in ((box_a, "A", ax_qa), (box_b, "B", ax_qb)):
            active = who == name and not done_ep
            box.set_xy((c0, NR - r0 - 1))
            box.set_visible(active)
            axm.title.set_fontweight("bold" if active else "normal")
            axm.title.set_color("#0033cc" if active else "black")
        if done_ep:
            coin.set_text("")
            formula.set_text("")
        else:
            coin.set_text(f"rzut monetą → aktualizuję Q_{who}")
            o = "B" if who == "A" else "A"
            formula.set_text(f"Q_{who}(s,a) ← Q_{who}(s,a) + α·[ r + γ·Q_{o}(s', argmax Q_{who}(s',·)) − Q_{who}(s,a) ]")

        msg = f"Epizod {ep}   krok {k + 1}/{n}   ruch {MOVE_NAMES[rec['acts'][k]]}   r = {r_k:+.0f}"
        if speed > 1:
            msg += f"   (przyspieszenie ×{speed})"
        if done_ep:
            n_sw = int(swamps[ep - 1])
            sw_txt = "ani razu w bagnie" if n_sw == 0 else f"w bagnie: {n_sw}×"
            msg = (f"Epizod {ep}: cel osiągnięty w {n} krokach ({sw_txt})" if p1 == GOAL
                   else f"Epizod {ep}: limit kroków")
        status.set_text(msg)

        len_line.set_data(x[:ep], len_s[:ep])
        len_dot.set_data([ep], [len_s[ep - 1]])
        sw_line.set_data(x[:ep], sw_s[:ep])
        sw_dot.set_data([ep], [sw_s[ep - 1]])
        return []

    if out is None:          # tryb podglądu pojedynczych klatek
        return fig, update, frames
    anim = FuncAnimation(fig, update, frames=len(frames), interval=60, blit=False)
    if show:
        plt.show()
    else:
        anim.save(out, writer=PillowWriter(fps=16), dpi=72)
        print(f"Zapisano {out} ({len(frames)} klatek)")


def safe_path_len():
    """Najkrótsza droga ze startu do celu omijająca bagno (BFS)."""
    dist = {START: 0}
    dq = deque([START])
    while dq:
        s = dq.popleft()
        for dr, dc in MOVES:
            n = (s[0] + dr, s[1] + dc)
            if (0 <= n[0] < NR and 0 <= n[1] < NC and not WALL[n] and not SWAMP[n]
                    and n not in dist):
                dist[n] = dist[s] + 1
                dq.append(n)
    return dist[GOAL]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--show", action="store_true")
    p.add_argument("--out", default="double_q_grid.gif")
    args = p.parse_args()

    lengths, swamps, _ = train()
    show_eps = SHOW_EPISODES or pick_episodes(lengths, swamps)
    _, _, recorded = train(record=show_eps)      # ten sam seed -> te same epizody
    print("Pokazywane epizody (kroki, wejścia w bagno):",
          {e: (int(lengths[e - 1]), int(swamps[e - 1])) for e in show_eps})
    make_animation(lengths, swamps, recorded, show_eps, out=args.out, show=args.show)


if __name__ == "__main__":
    main()

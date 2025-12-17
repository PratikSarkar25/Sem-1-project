"""
render_taxi_official_enhanced_final.py

Enhanced Taxi-v3 renderer (final) with right-side vertical clickable menu and attractive
Pickup (🧍 P) and Drop (🎯 D) markers using Theme B (Sky Blue / Tomato Red).

Features:
- Official-style Taxi-v3 5x5 map drawn programmatically
- Thick walls, taxi sprite, flash + pulse animations
- Right-side vertical clickable menu (NEXT PASSENGER / END SIMULATION)
- After successful drop: menu appears, simulation paused until user clicks
- Pickup marker: Sky Blue pill with emoji 🧍 and letter 'P'
- Drop marker: Tomato Red pill with emoji 🎯 and letter 'D'
- DQN toggle with 'L' (if dqn_taxi_final.pth exists)
- Controls: SPACE toggle auto (when not paused), WASD manual, P/O pick/drop, +/- FPS


"""

import time
import random
import pygame
import torch
import numpy as np
import torch.nn as nn
from custom_taxi_v3_random import CustomTaxiV3Env

# Developer-uploaded file path (history) — provided as a variable per request
UPLOADED_FILE_URL = r"/mnt/data/Screenshot 2025-11-20 103009.png"

# ---------------- Visual / UI config ----------------
CELL = 110
GRID_LINE = (60, 60, 60)
BG = (28, 28, 28)
TAXI_BODY = (245, 200, 0)
TAXI_SHADOW = (120, 80, 0)
TEXT_COLOR = (230, 230, 230)
LANDMARK_COLORS = [(255,225,0), (0,180,0), (200,30,30), (30,100,200)]
WALL_COLOR = (80, 80, 80)
FPS_MIN, FPS_MAX = 1, 30

# Right-side menu layout (flat modern)
MENU_WIDTH = 300
MENU_PADDING = 18
BUTTON_HEIGHT = 58
BUTTON_SPACING = 18
BUTTON_RADIUS = 10
BTN_NEXT_COLOR = (56, 181, 74)     # green
BTN_NEXT_HOVER = (78, 205, 92)
BTN_END_COLOR = (220, 68, 55)      # red
BTN_END_HOVER = (235, 90, 80)
BTN_TEXT_COLOR = (255, 255, 255)

# Theme B colors for P/D markers
PILL_P_COLOR = (67, 161, 255)   # Sky Blue #43A1FF
PILL_D_COLOR = (255, 87, 74)    # Tomato Red #FF574A
PILL_TEXT_COLOR = (255, 255, 255)

# ---------------- simple Q-network (same as trainer) ----------------
class QNetwork(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )
    def forward(self, x):
        return self.net(x)

# ---------------- helper visuals ----------------
def draw_wall_between(screen, a_cell, b_cell):
    ar, ac = a_cell
    br, bc = b_cell
    ax = ac * CELL
    ay = ar * CELL
    bx = bc * CELL
    by = br * CELL
    thickness = 10
    inset = 6
    if ar == br and abs(ac - bc) == 1:  # vertical wall
        left_col = min(ac, bc)
        x = left_col * CELL + CELL - thickness//2 - inset
        pygame.draw.rect(screen, WALL_COLOR, (x, ay + inset, thickness, CELL - inset*2))
    elif ac == bc and abs(ar - br) == 1:  # horizontal wall
        top_row = min(ar, br)
        y = top_row * CELL + CELL - thickness//2 - inset
        pygame.draw.rect(screen, WALL_COLOR, (ax + inset, y, CELL - inset*2, thickness))


def draw_background(screen, env):
    screen.fill(BG)
    # draw landmarks
    for idx, loc in enumerate(getattr(env, "locs", [])):
        lr, lc = loc
        col = LANDMARK_COLORS[idx % len(LANDMARK_COLORS)]
        rect = pygame.Rect(lc * CELL + 6, lr * CELL + 6, CELL - 12, CELL - 12)
        pygame.draw.rect(screen, col, rect)
        pygame.draw.rect(screen, (max(0,col[0]-40), max(0,col[1]-40), max(0,col[2]-40)), rect, 3)

    # grid
    for r in range(env.rows):
        for c in range(env.cols):
            rect = pygame.Rect(c * CELL, r * CELL, CELL, CELL)
            pygame.draw.rect(screen, GRID_LINE, rect, 2)

    # walls
    drawn = set()
    for (a,b) in env.walls:
        key = tuple(sorted([a,b]))
        if key in drawn:
            continue
        draw_wall_between(screen, a, b)
        drawn.add(key)

# programmatic taxi sprite
def draw_taxi_sprite(screen, cx, cy, scale=1.0, occupied=False):
    w = int(CELL * 0.45 * scale)
    h = int(CELL * 0.28 * scale)
    rect = pygame.Rect(0,0,w,h)
    rect.center = (cx, cy)
    pygame.draw.rect(screen, TAXI_BODY, rect, border_radius=8)
    pygame.draw.rect(screen, TAXI_SHADOW, rect, 3, border_radius=8)
    # windows
    win_w = int(w*0.35); win_h = int(h*0.35)
    wx = cx - w//4; wy = cy - h//6
    pygame.draw.rect(screen, (30,30,30), (wx, wy, win_w, win_h), border_radius=3)
    pygame.draw.rect(screen, (30,30,30), (wx + w//3, wy, win_w, win_h), border_radius=3)
    wheel_r = max(3, int(h*0.2))
    pygame.draw.circle(screen, (20,20,20), (cx - w//3, cy + h//2 - wheel_r), wheel_r)
    pygame.draw.circle(screen, (20,20,20), (cx + w//3, cy + h//2 - wheel_r), wheel_r)
    if occupied:
        pygame.draw.circle(screen, (0,0,0), (cx, cy - h//2 - 8), 6)

# flash animation
class FlashAnim:
    def __init__(self):
        self.t = 0.0
        self.duration = 0.45
        self.active = False
        self.cell = None
    def trigger(self, cell):
        self.cell = cell
        self.t = 0.0
        self.active = True
    def update_draw(self, dt, screen):
        if not self.active or self.cell is None: return
        self.t += dt
        r = self.t / self.duration
        if r >= 1.0:
            self.active = False
            return
        cr, cc = self.cell
        cx = cc * CELL + CELL//2
        cy = cr * CELL + CELL//2
        max_rad = CELL//1.6
        rad = int(max_rad * r)
        s = pygame.Surface((CELL, CELL), pygame.SRCALPHA)
        alpha = int(200 * (1.0 - r))
        pygame.draw.circle(s, (255,255,255, alpha), (CELL//2, CELL//2), rad)
        screen.blit(s, (cc * CELL, cr * CELL))

# UI helpers for flat buttons
def rounded_rect(surface, rect, color, radius):
    pygame.draw.rect(surface, color, rect, border_radius=radius)

def is_point_in_rect(x, y, rect):
    return rect.x <= x <= rect.x + rect.w and rect.y <= y <= rect.y + rect.h

# Draw P/D pill markers (Emoji + letter) Theme B
def draw_pd_marker(screen, cell_pos, emoji, letter, pill_color, font):
    r, c = cell_pos
    # place at top-left corner of the cell with some padding
    x = c * CELL + 10
    y = r * CELL + 8
    w = CELL - 20
    h = 36
    rect = pygame.Rect(x, y, w, h)
    pygame.draw.rect(screen, pill_color, rect, border_radius=12)
    # emoji and letter
    try:
        # use font that supports emoji; fallback to basic text
        emoji_surf = font.render(emoji + ' ' + letter, True, PILL_TEXT_COLOR)
    except Exception:
        emoji_surf = font.render(letter, True, PILL_TEXT_COLOR)
    screen.blit(emoji_surf, (x + 10, y + (h - emoji_surf.get_height())//2))

# ---------------- main renderer ----------------
def main():
    pygame.init()
    pygame.display.set_caption("Taxi-v3 Enhanced (Right-side Menu + P/D)")
    font = pygame.font.SysFont("Segoe UI Emoji", 20)  # emoji-capable font if available
    small = pygame.font.SysFont("Consolas", 14)

    env = CustomTaxiV3Env()
    map_w = env.cols * CELL
    map_h = env.rows * CELL
    screen = pygame.display.set_mode((map_w + MENU_WIDTH, map_h + 8))
    clock = pygame.time.Clock()
    running = True

    auto_random = True
    use_dqn = False
    fps = 8

    # Load DQN if available
    q_net = None
    try:
        q_net = QNetwork(7, 6)
        q_net.load_state_dict(torch.load("dqn_taxi_final.pth", map_location=torch.device('cpu')))
        q_net.eval()
        print("Loaded dqn_taxi_final.pth — press 'L' to toggle trained agent.")
    except Exception as e:
        q_net = None

    flash = FlashAnim()
    obs, _ = env.reset()
    episode_done = False
    scale_anim = 1.0
    scale_speed = 6.0

    # Menu geometry (right-side vertical)
    menu_x = map_w
    menu_y = 20
    btn_w = MENU_WIDTH - 2*MENU_PADDING
    next_btn_rect = pygame.Rect(menu_x + MENU_PADDING, menu_y + 40, btn_w, BUTTON_HEIGHT)
    end_btn_rect = pygame.Rect(menu_x + MENU_PADDING, menu_y + 40 + BUTTON_HEIGHT + BUTTON_SPACING, btn_w, BUTTON_HEIGHT)

    menu_visible = False

    while running:
        dt = clock.get_time() / 1000.0
        mouse_x, mouse_y = pygame.mouse.get_pos()
        clicked = False

        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                clicked = True
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_SPACE:
                    if not menu_visible:
                        auto_random = not auto_random
                elif ev.key == pygame.K_PLUS or ev.key == pygame.K_EQUALS:
                    fps = min(FPS_MAX, fps + 1)
                elif ev.key == pygame.K_MINUS or ev.key == pygame.K_UNDERSCORE:
                    fps = max(FPS_MIN, fps - 1)
                elif ev.key == pygame.K_l:
                    if q_net is not None and not menu_visible:
                        use_dqn = not use_dqn
                # manual movement (only when not auto and not menu visible)
                if not auto_random and not menu_visible:
                    if ev.key == pygame.K_w: a = 1
                    elif ev.key == pygame.K_s: a = 0
                    elif ev.key == pygame.K_d: a = 2
                    elif ev.key == pygame.K_a: a = 3
                    elif ev.key == pygame.K_p: a = 4
                    elif ev.key == pygame.K_o: a = 5
                    else: a = None
                    if a is not None:
                        obs, r, done, _, _ = env.step(a)
                        if r == 20: flash.trigger(env.taxi_pos)
                        if r == 50:
                            flash.trigger(env.taxi_pos)
                            episode_done = True
                            menu_visible = True

        # choose action only if episode not done and menu not visible
        action = None
        if not episode_done and not menu_visible:
            if auto_random:
                if use_dqn and q_net is not None:
                    with torch.no_grad():
                        action = q_net(torch.tensor(obs, dtype=torch.float32)).argmax().item()
                else:
                    action = env.action_space.sample()

            if action is not None:
                obs, r, done, _, _ = env.step(action)
                if r == 20: flash.trigger(env.taxi_pos)
                if r == 50:
                    flash.trigger(env.taxi_pos)
                    episode_done = True
                    menu_visible = True
                if done:
                    episode_done = True
                    menu_visible = True

        # drawing map
        draw_background(screen, env)
        flash.update_draw(dt, screen)

        # taxi scale animation
        if flash.active:
            scale_anim = 1.0 + 0.18 * (1.0 - abs((flash.t / flash.duration) - 0.5) * 2)
        else:
            scale_anim += (1.0 - scale_anim) * min(1.0, scale_speed * dt)

        # draw P/D markers (Emoji + Letter)
        # env.customer_pos and env.destination_pos are (row, col) in this env
        # draw passenger marker (🧍 P) at customer_pos
        draw_pd_marker(screen, env.customer_pos, "🧍", "P", PILL_P_COLOR, font)
        draw_pd_marker(screen, env.destination_pos, "🎯", "D", PILL_D_COLOR, font)

        # draw taxi
        tr, tc = env.taxi_pos
        cx = tc * CELL + CELL//2
        cy = tr * CELL + CELL//2
        draw_taxi_sprite(screen, cx, cy, scale=scale_anim, occupied=bool(env.has_customer))

        # draw right-side panel background
        panel_rect = pygame.Rect(map_w, 0, MENU_WIDTH, map_h + 8)
        pygame.draw.rect(screen, (22,22,22), panel_rect)

        # draw status at top of panel
        title = font.render("Simulation", True, TEXT_COLOR)
        screen.blit(title, (menu_x + MENU_PADDING, 8))
        sub = small.render(f"auto={'ON' if auto_random else 'OFF'}  dqn={'ON' if use_dqn else 'OFF'}  FPS={fps}", True, (190,190,190))
        screen.blit(sub, (menu_x + MENU_PADDING, 30))

        # If menu_visible -> draw vertical buttons with hover/click
        if menu_visible:
            # panel message
            msg1 = font.render("Passenger delivered!", True, (240,240,240))
            screen.blit(msg1, (menu_x + MENU_PADDING, menu_y))
            # NEXT button
            hovering_next = is_point_in_rect(mouse_x, mouse_y, next_btn_rect)
            next_color = BTN_NEXT_HOVER if hovering_next else BTN_NEXT_COLOR
            rounded_rect(screen, next_btn_rect, next_color, BUTTON_RADIUS)
            next_text = font.render("NEXT PASSENGER", True, BTN_TEXT_COLOR)
            tx = next_btn_rect.x + (next_btn_rect.w - next_text.get_width())//2
            ty = next_btn_rect.y + (next_btn_rect.h - next_text.get_height())//2
            screen.blit(next_text, (tx, ty))

            # END button
            hovering_end = is_point_in_rect(mouse_x, mouse_y, end_btn_rect)
            end_color = BTN_END_HOVER if hovering_end else BTN_END_COLOR
            rounded_rect(screen, end_btn_rect, end_color, BUTTON_RADIUS)
            end_text = font.render("END SIMULATION", True, BTN_TEXT_COLOR)
            tx2 = end_btn_rect.x + (end_btn_rect.w - end_text.get_width())//2
            ty2 = end_btn_rect.y + (end_btn_rect.h - end_text.get_height())//2
            screen.blit(end_text, (tx2, ty2))

            # handle clicks
            if clicked:
                # NEXT clicked?
                if hovering_next:
                    obs, _ = env.reset()
                    episode_done = False
                    menu_visible = False
                    flash.active = False
                    scale_anim = 1.0
                # END clicked?
                elif hovering_end:
                    pygame.display.flip()
                    pygame.time.wait(200)
                    pygame.quit()
                    return
        else:
            # show hint when menu not visible
            hint = small.render("Drop to see options (Right-side). SPACE toggles auto.", True, (170,170,170))
            screen.blit(hint, (menu_x + MENU_PADDING, map_h - 40))

        pygame.display.flip()
        clock.tick(fps)

    pygame.quit()

if __name__ == '__main__':
    main()

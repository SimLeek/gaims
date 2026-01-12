import stable_retro as retro
import pygame
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CUSTOM_INTEGRATIONS = "/home/simleek/rom/curious"
retro.data.Integrations.add_custom_path(CUSTOM_INTEGRATIONS)

ACTION_NAMES = [
    "UP", "DOWN", "LEFT", "RIGHT",
    "A", "B", "Y", "X",
    "L", "R", "Z",
    "C-UP", "C-DOWN", "C-LEFT", "C-RIGHT",
    "SELECT", "START",
    "ESCAPE"
]

KEY_TO_ACTION_IDX = {
    pygame.K_w: ACTION_NAMES.index("UP"),
    pygame.K_s: ACTION_NAMES.index("DOWN"),
    pygame.K_a: ACTION_NAMES.index("LEFT"),
    pygame.K_d: ACTION_NAMES.index("RIGHT"),
    pygame.K_KP_PERIOD: ACTION_NAMES.index("A"),
    pygame.K_KP0: ACTION_NAMES.index("B"),
    pygame.K_KP1: ACTION_NAMES.index("Y"),
    pygame.K_KP3: ACTION_NAMES.index("X"),
    pygame.K_KP4: ACTION_NAMES.index("L"),
    pygame.K_KP6: ACTION_NAMES.index("R"),
    pygame.K_KP5: ACTION_NAMES.index("Z"),
    pygame.K_i: ACTION_NAMES.index("C-UP"),
    pygame.K_k: ACTION_NAMES.index("C-DOWN"),
    pygame.K_j: ACTION_NAMES.index("C-LEFT"),
    pygame.K_l: ACTION_NAMES.index("C-RIGHT"),
    pygame.K_BACKSPACE: ACTION_NAMES.index("SELECT"),
    pygame.K_RETURN: ACTION_NAMES.index("START"),
    pygame.K_ESCAPE: ACTION_NAMES.index("ESCAPE"),
}


# --- Utilities for Numpy-based Rendering ---

def draw_text_on_array(frame, text, position="center", color=(255, 255, 0), font_size=48):
    """Draws text onto a numpy array (H, W, 3) and returns a new numpy array."""
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", font_size)
    except:
        font = ImageFont.load_default(font_size)

    if position == "center":
        bbox = draw.textbbox((0, 0), text, font=font)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw_pos = ((frame.shape[1] - w) // 2, (frame.shape[0] - h) // 2)
    else:
        draw_pos = position

    draw.text(draw_pos, text, fill=color, font=font)
    return np.array(img)


def wrap_text(text, font, max_width):
    words = text.split(' ')
    lines = []
    current_line = []
    for word in words:
        test_line = ' '.join(current_line + [word])
        bbox = font.getbbox(test_line)
        if bbox[2] - bbox[0] <= max_width:
            current_line.append(word)
        else:
            if current_line: lines.append(' '.join(current_line))
            current_line = [word]
    if current_line: lines.append(' '.join(current_line))
    return lines


# --- Default Callbacks (Human) ---

def default_input_fn():
    """Default: Reads keyboard and returns numpy action array."""
    pygame.event.pump()  # Keep window responsive
    keys = pygame.key.get_pressed()
    action_array = np.zeros(len(ACTION_NAMES), dtype=np.int8)
    for key_code, action_idx in KEY_TO_ACTION_IDX.items():
        if keys[key_code]:
            action_array[action_idx] = 1
    return action_array


def default_display_fn(frame):
    """Default: Blits a numpy array to the Pygame screen."""
    screen = pygame.display.get_surface()
    if screen is None:
        screen = pygame.display.set_mode((640, 480))

    # Pygame expects (W, H, 3), Retro/PIL gives (H, W, 3)
    surf = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
    # Standardize output size for the window
    if surf.get_size() != (640, 480):
        surf = pygame.transform.scale(surf, (640, 480))

    screen.blit(surf, (0, 0))
    pygame.display.flip()


# --- Core Logic ---

def render_game_list(games, selected_idx, width=640, height=480):
    img = Image.new('RGB', (width, height), color='black')
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 32)
        title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 24)
    except:
        font = ImageFont.load_default(24)


        title_font = font

    line_height = 40
    visible_lines = (height - 100) // line_height
    start_idx = max(0, selected_idx - visible_lines // 2)
    end_idx = min(len(games), start_idx + visible_lines)

    title_lines = wrap_text("SELECT A GAME (A/ENTER to start, W/S to navigate)", title_font, width - 40)
    y = 10
    for line in title_lines:
        draw.text((20, y), line, fill='white', font=title_font)
        y += 30

    y = 100
    for i in range(start_idx, end_idx):
        game = games[i]
        game_lines = wrap_text(game, font, width - 100)
        if i == selected_idx:
            total_height = len(game_lines) * line_height
            draw.rectangle([32, y - 8, width - 40, y + total_height - 8], outline='yellow', width=3)
            for line in game_lines:
                draw.text((40, y), line, fill='yellow', font=font)
                y += line_height
        else:
            for line in game_lines:
                draw.text((40, y), line, fill='white', font=font)
                y += line_height
    return np.array(img)


def game_selection_loop(games, input_fn, display_fn):
    selected_idx = 0
    clock = pygame.time.Clock()
    last_up, last_down, last_select = False, False, False

    while True:
        action_array = input_fn()

        # Check for program quit via ESC+Z in selector
        if action_array[ACTION_NAMES.index("ESCAPE")] and action_array[ACTION_NAMES.index("Z")]:
            return None

        # Navigation
        if action_array[ACTION_NAMES.index("UP")] and not last_up:
            selected_idx = (selected_idx - 1) % len(games)
        last_up = action_array[ACTION_NAMES.index("UP")] > 0

        if action_array[ACTION_NAMES.index("DOWN")] and not last_down:
            selected_idx = (selected_idx + 1) % len(games)
        last_down = action_array[ACTION_NAMES.index("DOWN")] > 0

        # Selection
        select_pressed = action_array[ACTION_NAMES.index("START")] or action_array[ACTION_NAMES.index("A")]
        if select_pressed and not last_select:
            return games[selected_idx]
        last_select = select_pressed

        frame = render_game_list(games, selected_idx)
        display_fn(frame)
        clock.tick(30)


def play_game(game_id, input_fn, display_fn):
    is_n64 = game_id.endswith("-N64")
    action_type = retro.Actions.FILTERED if is_n64 else retro.Actions.ALL

    env = retro.make(
        game=game_id,
        render_mode="rgb_array",
        use_restricted_actions=action_type,
        inttype=retro.data.Integrations.ALL
    )

    obs, info = env.reset()
    clock = pygame.time.Clock()
    done, paused = False, False
    last_escape, last_start = False, False

    while not done:
        action_array = input_fn()

        # Logic for Pause and Exit
        escape_pressed = action_array[ACTION_NAMES.index("ESCAPE")]
        if escape_pressed and not last_escape:
            if action_array[ACTION_NAMES.index("Z")]:
                done = True
                continue
            if action_array[ACTION_NAMES.index("START")]:
                paused = not paused
        last_escape = escape_pressed

        # Environment Step
        if not paused:
            # Map unified action array to env buttons
            env_action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
            for i, name in enumerate(ACTION_NAMES):
                if action_array[i] and name in env.buttons:
                    env_action[env.buttons.index(name)] = 1

            obs, reward, terminated, truncated, info = env.step(env_action)
            if terminated or truncated:
                obs, info = env.reset()

        # Frame Processing
        final_frame = obs.copy()
        if paused:
            final_frame = draw_text_on_array(final_frame, "PAUSED")

        display_fn(final_frame)
        clock.tick(60)

    env.close()


def run_system(input_callback=default_input_fn, display_callback=default_display_fn):
    """Main entry point that takes input and output providers."""
    pygame.init()

    games = sorted(retro.data.list_games(retro.data.Integrations.ALL))
    # Filter for actually available ROMs
    available_games = []
    for g in games:
        try:
            retro.data.get_romfile_path(g, retro.data.Integrations.ALL)
            available_games.append(g)
        except FileNotFoundError:
            continue

    if not available_games:
        print("No games found.")
        return

    while True:
        selected = game_selection_loop(available_games, input_callback, display_callback)
        if selected is None:
            continue
        play_game(selected, input_callback, display_callback)

    pygame.quit()


if __name__ == "__main__":
    # To run as AI, simply replace these functions
    run_system(
        input_callback=default_input_fn,
        display_callback=default_display_fn
    )
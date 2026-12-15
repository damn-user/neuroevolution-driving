import torch, pygame, math, copy, time
import torch.nn as nn


class brain(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Linear(in_features=8, out_features=10),
            nn.Tanh(),
            nn.Linear(in_features=10, out_features=2),
        )

    def forward(self, x):
        with torch.no_grad():
            x = self.conv1(x)
            gaz = torch.sigmoid(x[0])
            rot = torch.tanh(x[1])

            return torch.stack((gaz, rot))


class Car:
    def __init__(self):
        self.x = START_X
        self.y = START_Y
        self.angle = START_ANGLE
        self.brain = brain()
        self.alive = True
        self.radars = []
        self.target_idx = 1
        self.laps = 0

    def get_sensors(self, road_surf):
        lid_dist = []
        self.radars.clear()

        for lid in range(8):
            lid_angle = self.angle + 45 * lid
            ray_len = 0
            x, y = int(self.x), int(self.y)

            while ray_len < max_len:
                x = int(self.x - ray_len * math.sin(math.radians(lid_angle)))
                y = int(self.y - ray_len * math.cos(math.radians(lid_angle)))

                if not (0 <= x < width and 0 <= y < height):
                    break
                if road_surf.get_at((x, y)) == GRAY_COLOR:
                    break
                ray_len += 4

            self.radars.append((x, y))
            lid_dist.append(ray_len / max_len)

        return torch.tensor(lid_dist, dtype=torch.float32)

    def update(self):
        if not self.alive:
            return

        self.lids = self.get_sensors(road_surf)
        self.out = self.brain(self.lids)

        self.st_gas = round(self.out[0].item())
        self.st_rotate = round(self.out[1].item())

        if self.st_gas == 1:
            self.x -= speed * math.sin(math.radians(self.angle))
            self.y -= speed * math.cos(math.radians(self.angle))

        if self.st_rotate == 1:
            self.angle -= rot_speed

        if self.st_rotate == -1:
            self.angle += rot_speed

        target_x, target_y = track_points[self.target_idx]
        if math.hypot(target_x - self.x, target_y - self.y) < 65:
            self.target_idx = (self.target_idx + 1) % len(track_points)
            if self.target_idx == 1:
                self.laps += 1

        if (
            not (0 <= int(self.x) < width and 0 <= int(self.y) < height)
            or road_surf.get_at((int(self.x), int(self.y))) == GRAY_COLOR
        ):
            self.alive = False

    def draw(self):
        if not self.alive:
            return

        rotated_car = pygame.transform.rotate(car_surf, self.angle)
        car_rect = rotated_car.get_rect(center=(self.x, self.y))

        screen.blit(rotated_car, car_rect)


max_len = 200

pygame.init()

width = 800
height = 500

screen = pygame.display.set_mode((width, height))
pygame.display.set_caption("ai")

font = pygame.font.SysFont("arial", 24)
big_font = pygame.font.SysFont("arial", 48)
count_font = pygame.font.SysFont("arial", 84)

START_ANGLE = -90
START_X, START_Y = 200, 420
speed = 4
rot_speed = 4

GRAY_COLOR = (30, 30, 30, 255)

road_surf = pygame.Surface((width, height))
road_surf.fill((30, 30, 30))

track_points = [
    (130, 420),
    (500, 420),
    (550, 320),
    (700, 340),
    (710, 120),
    (520, 90),
    (430, 210),
    (310, 210),
    (250, 90),
    (100, 110),
    (90, 270),
    (160, 330),
]

pygame.draw.lines(road_surf, (220, 50, 50), True, track_points, 104)
for p in track_points:
    pygame.draw.circle(road_surf, (220, 50, 50), p, 52)

pygame.draw.lines(road_surf, (40, 40, 45), True, track_points, 90)
for p in track_points:
    pygame.draw.circle(road_surf, (40, 40, 45), p, 45)

pygame.draw.lines(road_surf, (90, 90, 100), True, track_points, 2)
pygame.draw.line(road_surf, (255, 255, 255), (200, 375), (200, 465), 5)

car_surf = pygame.image.load("car_img.png").convert_alpha()
car_surf = pygame.transform.rotate(car_surf, 90)
car_surf = pygame.transform.smoothscale(car_surf, (50, 50))
car_surf.fill((255, 0, 0), special_flags=pygame.BLEND_RGBA_MULT)

p_car_surf = pygame.image.load("car_img.png").convert_alpha()
p_car_surf = pygame.transform.rotate(p_car_surf, 90)
p_car_surf = pygame.transform.smoothscale(p_car_surf, (50, 50))

weights = torch.load("champion.pth")

car = Car()
car.brain.load_state_dict(weights)
car.brain.eval()

x, y = START_X, START_Y
p_angle = START_ANGLE
p_target_idx = 1
p_laps = 0
total_laps = 3

lose = False
win = False
paused = False

countdown_timer = 180

btn_resume = pygame.Rect(width // 2 - 100, height // 2 - 30, 200, 45)
btn_restart = pygame.Rect(width // 2 - 100, height // 2 + 30, 200, 45)

overlay = pygame.Surface((width, height), pygame.SRCALPHA)
overlay.fill((0, 0, 0, 160))

clock = pygame.time.Clock()

run = True
while run:
    for e in pygame.event.get():
        if e.type == pygame.QUIT:
            run = False

        if e.type == pygame.KEYDOWN:
            if e.key == pygame.K_ESCAPE and not lose and not win:
                paused = not paused
            if e.key == pygame.K_r:
                car = Car()
                car.brain.load_state_dict(weights)
                car.brain.eval()
                x, y = START_X, START_Y
                p_angle = START_ANGLE
                p_target_idx = 1
                p_laps = 0
                lose = False
                win = False
                paused = False
                countdown_timer = 180

        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            if paused and btn_resume.collidepoint(e.pos):
                paused = False
            if (paused or lose or win) and btn_restart.collidepoint(e.pos):
                car = Car()
                car.brain.load_state_dict(weights)
                car.brain.eval()
                x, y = START_X, START_Y
                p_angle = START_ANGLE
                p_target_idx = 1
                p_laps = 0
                lose = False
                win = False
                paused = False
                countdown_timer = 180

    if not paused and not lose and not win:
        if countdown_timer > 0:
            countdown_timer -= 1
        else:
            keys = pygame.key.get_pressed()

            if keys[pygame.K_w]:
                x -= speed * math.sin(math.radians(p_angle))
                y -= speed * math.cos(math.radians(p_angle))

            if keys[pygame.K_s]:
                x += (speed * 0.5) * math.sin(math.radians(p_angle))
                y += (speed * 0.5) * math.cos(math.radians(p_angle))

            if keys[pygame.K_d]:
                p_angle -= rot_speed

            if keys[pygame.K_a]:
                p_angle += rot_speed

            target_x, target_y = track_points[p_target_idx]
            if math.hypot(target_x - x, target_y - y) < 65:
                p_target_idx = (p_target_idx + 1) % len(track_points)
                if p_target_idx == 1:
                    p_laps += 1

            if (
                not (0 <= int(x) < width and 0 <= int(y) < height)
                or road_surf.get_at((int(x), int(y))) == GRAY_COLOR
            ):
                lose = True

            car.update()

            if p_laps >= total_laps:
                win = True
            elif car.laps >= total_laps:
                lose = True

    screen.blit(road_surf, (0, 0))

    car.draw()

    p_car_surf_rot = pygame.transform.rotate(p_car_surf, p_angle)
    p_car_rect = p_car_surf_rot.get_rect(center=(x, y))
    screen.blit(p_car_surf_rot, p_car_rect)

    hud = font.render(
        f"YOU: {p_laps}/{total_laps}   |   AI: {car.laps}/{total_laps}   |   ESC - pause",
        True,
        (255, 255, 255),
    )
    screen.blit(hud, (20, 10))

    if countdown_timer > 0 and not paused:
        num = math.ceil(countdown_timer / 60)
        c_text = count_font.render(str(num), True, (255, 220, 50))
        screen.blit(c_text, c_text.get_rect(center=(width // 2, height // 2)))

    if paused or lose or win:
        screen.blit(overlay, (0, 0))

        if paused:
            title = big_font.render("PAUSE", True, (255, 255, 255))
            screen.blit(title, title.get_rect(center=(width // 2, height // 2 - 90)))

            pygame.draw.rect(screen, (60, 140, 80), btn_resume, border_radius=8)
            t_res = font.render("RESUME", True, (255, 255, 255))
            screen.blit(t_res, t_res.get_rect(center=btn_resume.center))

        elif win:
            title = big_font.render("YOU WIN!", True, (80, 255, 100))
            screen.blit(title, title.get_rect(center=(width // 2, height // 2 - 60)))

        elif lose:
            title = big_font.render("YOU LOSE", True, (255, 80, 80))
            screen.blit(title, title.get_rect(center=(width // 2, height // 2 - 60)))

        pygame.draw.rect(screen, (70, 110, 180), btn_restart, border_radius=8)
        t_rest = font.render("RESTART (R)", True, (255, 255, 255))
        screen.blit(t_rest, t_rest.get_rect(center=btn_restart.center))

    pygame.display.flip()
    clock.tick(60)

pygame.quit()

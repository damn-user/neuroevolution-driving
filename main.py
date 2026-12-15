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

    def mutation(self):
        child = copy.deepcopy(self)
        with torch.no_grad():
            for param in child.parameters():
                param.add_(torch.randn_like(param) * 0.1)
        return child


class Car:
    def __init__(self):
        self.x = START_X
        self.y = START_Y
        self.angle = START_ANGLE
        self.brain = brain()
        self.alive = True
        self.coin = 0
        self.radars = []
        self.target_idx = 1
        self.frames_without_target = 0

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
        dist = math.hypot(target_x - self.x, target_y - self.y)

        if dist < 55:
            self.coin += 100
            self.target_idx = (self.target_idx + 1) % len(track_points)
            self.frames_without_target = 0
        else:
            self.frames_without_target += 1

        if self.frames_without_target > 240:
            self.alive = False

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

font = pygame.font.SysFont("aria", 24)

START_ANGLE = -90
angle = START_ANGLE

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

generate_cnt = 50

cars = [Car() for _ in range(generate_cnt)]

time_start = time.perf_counter()
flag = True
generation = 0
alive_in_generation = 0

champion_brain = None

clock = pygame.time.Clock()

f = 0

run = True
while run:
    for e in pygame.event.get():
        if e.type == pygame.QUIT:
            run = False

        if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
            flag = not flag

        if (
            e.type == pygame.KEYDOWN
            and e.key == pygame.K_s
            and champion_brain is not None
        ):
            torch.save(champion_brain.state_dict(), "champion.pth")
            print("champion save")

    screen.blit(road_surf, (0, 0))

    alive_count = 0
    for car in cars:
        if car.alive:
            car.update()
            car.draw()

            alive_count += 1

    if (alive_count == 0 or time.perf_counter() - time_start >= 20) and flag:
        generation += 1

        champion_score = -1

        new_cars = []
        for car in cars:
            if car.coin >= champion_score:
                champion_score = car.coin
                champion_brain = car.brain
            else:
                pass

        for c in range(generate_cnt):
            new_car = Car()

            if c == 0:
                new_car.brain = copy.deepcopy(champion_brain)

            elif 0 < c < 5:
                pass

            else:
                new_car.brain = champion_brain.mutation()

            new_cars.append(new_car)

        if f != 5:
            alive_in_generation += alive_count
            f += 1
        else:
            alive_in_generation = alive_count
            f = 1

        cars = new_cars
        time_start = time.perf_counter()

    res = 0
    if f != 0:
        res = round(alive_in_generation / f)

    text = font.render(
        f"alive: {alive_count} / {generate_cnt} | generation: {generation} | average survival rate = {res} / {generate_cnt} | restart = {flag}",
        True,
        (255, 255, 255),
    )
    screen.blit(text, ((width / 2) - 250, 0))

    pygame.display.flip()
    clock.tick(60)

pygame.quit()

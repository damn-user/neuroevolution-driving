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

                if radar_view:
                    pygame.draw.line(screen, (0, 255, 0), (self.x, self.y), (x, y))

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

car = Car()
car.brain.load_state_dict(torch.load("champion.pth"))
car.brain.eval()

clock = pygame.time.Clock()

radar_view = False

run = True
while run:
    for e in pygame.event.get():
        if e.type == pygame.QUIT:
            run = False

        if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
            radar_view = not radar_view

    screen.blit(road_surf, (0, 0))

    if car.alive:
        car.update()
        car.draw()

    pygame.display.flip()
    clock.tick(60)

pygame.quit()

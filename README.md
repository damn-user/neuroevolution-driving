# 🏎️ NeuroEvolution Cars AI

A self-driving car simulation project trained from scratch using **Neuroevolution (Genetic Algorithm)** built with **PyTorch** and **Pygame**. The project includes population generation, weight mutation, automated selection of the fittest drivers, and an interactive race mode where a human player competes against the trained AI.



https://github.com/user-attachments/assets/87cbd24e-0555-4f96-a793-f367d331299e



## 🧠 How It Works

* **Agent Vision (Sensors):** Each car casts **8 radar rays** around itself (every 45 degrees) to measure the exact distance to the track boundaries.
* **Brain (Neural Network):** Each agent is controlled by a feedforward neural network (`torch.nn.Module`) that takes 8 normalized radar distances as input. After passing through a hidden layer with a `Tanh` activation function, it outputs 2 control signals: throttle (acceleration) and steering angle (left/right).
* **Genetic Algorithm:**
  * Each generation consists of a population of 50 cars navigating a track with invisible checkpoints.
  * Cars earn fitness points (+100 coins) for reaching each checkpoint. If a car stalls or crashes into a wall, its run ends immediately.
  * At the end of a generation, the "champion" with the highest fitness score is selected. Its neural network weights are cloned, slightly mutated with Gaussian noise, and used to populate the next generation.

---

## 🏆 Champion Models (`weights/`)

Two different training strategies were implemented. Here is how the models differ and when to use each one:

| Model Name | Training Conditions | Driving Style & Behavior | Best Suited For |
| :--- | :--- | :--- | :--- |
| **`champion.pth`** | Trained at **standard** simulation speed. | Drives smoothly, hugs corners cleanly, and takes optimal, safe trajectories. | Standard gameplay settings and classic AI demonstration. |
| **`champion2.pth`** | Trained at **high** simulation speed. | Exhibits hyper-fast reactions, handles aggressive maneuvers, and avoids oversteering at high velocities. | Fast-paced racing or when global simulation speed/acceleration is modified. |

---

## 📁 Project Structure

* **`main.py`** — Runs the genetic algorithm training loop where 50 agents learn from scratch. Press `S` at any time to save the current generation's champion weights.
* **`champion_road.py`** — Showcases a single trained champion driving on the track with toggleable radar ray visualization.
* **`race.py`** — Interactive 3-lap race mode pitting the human player (white car) against the trained AI (red car), complete with a countdown timer and pause menu.
* **`weights/`** — Directory containing the saved PyTorch model weights (`champion.pth` and `champion2.pth`).
* **`car_img.png`** — Sprite asset used for rendering the vehicles.
* **`requirements.txt`** — List of required Python packages.
* **`.gitignore`** — Excludes Python and PyTorch cache files from version control.

---

## 🛠️ Setup & Controls

### 1. Clone the Repository
```bash
git clone https://github.com/damn-user/neuroevolution-driving.git
cd neuroevolution-driving
```

### 2. Install Dependencies
Ensure you have Python 3.8+ installed, then run:
```bash
pip install -r requirements.txt
```

### 2. Running & Controls

* **Training Mode (Evolution from scratch):**
  Run the training script `main.py`.
  * `SPACE` — Toggle automatic generation timeout/restart.
  * `S` — Save the current champion's weights to `champion.pth`.

* **Champion Showcase Mode:**
  Run the demo script `champion_road.py`.
  * `SPACE` — Toggle real-time green radar ray visualization.

* **Race Mode (Player vs. AI):**
  Run the game script `race.py`.
  * `W`, `A`, `S`, `D` — Drive and steer your car.
  * `ESC` — Pause / Resume the game.
  * `R` — Quick restart the race.


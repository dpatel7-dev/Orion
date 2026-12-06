# Orion

Orion is Hyperion's model for **logistics**: a dispatcher that plans a van's route round a map of stops.

- **tsp**: visit every stop once and come back to the depot (the travelling salesperson)
- **cvrp**: the van carries so much, every stop wants some, and when it can't carry for the next stop it
  goes back to the depot to fill up (vehicle routing with a capacity)

At every stop, Orion looks at every place the van could go next and gives each a score; the van goes to
the best one. A small network does the scoring. It starts out driving like the **nearest-stop rule**
(always go to the nearest one), and learns to do better: it looks ahead at things like how crowded a
corner of the map is, how far each stop is from the depot, and what the van has left.

It's written to **train on Hyperion**. It learns by **evolution strategies**: each generation, a crowd of
slightly different dispatchers drive the same maps, and the dispatcher moves towards the ones whose
routes were shortest. Only forward passes, so only multiplies: every candidate stop of every map in a
batch is one row of one matrix, and a whole batch of vans choosing their next stop is two multiplies.

## Where the multiplies happen

| `--backend` | What does the multiplies | Speed |
|---|---|---|
| `numpy` (the default) | Hyperion's maths on this computer: int8 in, int32 out, **exactly** what the chip gives | fast |
| `fake` | the real command stream, answered by the pretend board in `hyperion-hardware/host` | slow |
| `board` | the real Arty A7-100T, over USB | the USB link is the slow part |
| `float` | no Hyperion: ordinary float maths, to compare against | fast |

`numpy`, `fake` and `board` give the same numbers bit for bit (the tests check it), so a run can start
on one and carry on on another with `--resume`. At the end of every run it says how long the same
multiplies would take on the Arty.

## Step by step

You need Python 3.9 or newer, and numpy.

1. **Get it.** In Terminal (Mac) or PowerShell (Windows):
   ```
   git clone https://github.com/dpatel7-dev/Orion
   cd Orion
   ```
2. **Get numpy**, once:
   ```
   python3 -m pip install numpy
   ```
   (On Windows, type `py` instead of `python3`, here and below.)
3. **Check it works** (the tests, a few seconds):
   ```
   python3 -m unittest discover -s tests -v
   ```
   Every line should end in `ok`. The one that says `skipped` is the pretend board: step 6 turns it on.
4. **Train it**, with Hyperion's maths on this computer:
   ```
   python3 train.py
   ```
   Every 10 generations it prints how much shorter its routes are than the nearest-stop rule's, on 64
   maps it never trains on (`+9%` means 9% shorter). It saves to `runs/orion/` as it goes. Stop it with
   Ctrl+C; carry on with `python3 train.py --resume`.
5. **See how it drives:**
   ```
   python3 route.py
   python3 route.py --stops 50
   python3 route.py --draw route.svg
   ```
   It compares four ways on new maps: the nearest-stop rule, the same "untangled" (2-opt: wherever two
   legs of a trip cross, the bit between them is turned round), Orion, and Orion untangled. Open
   `route.svg` in a browser: one colour for each trip from the depot (the white square); bigger dots want more.
6. **The pretend board.** Put `hyperion-hardware` next to this folder:
   ```
   cd ..
   git clone https://github.com/dpatel7-dev/hyperion-hardware
   cd Orion
   python3 train.py --backend fake --generations 1 --pairs 2 --maps 4 --every 1 --out runs/fake
   ```
7. **The real board.** Load Hyperion's bitstream onto the Arty (see `hyperion-hardware/docs/BOARDS.md`),
   plug it in, then `python3 route.py --backend board --maps 5`, or carry on training with
   `python3 train.py --backend board --resume`. On Windows the host program needs pyserial once:
   `py -m pip install pyserial`.

## Options

`python3 train.py --help` lists them all. The useful ones:

- `--kind tsp` or `--kind cvrp`: only one kind of map (`both`, the default, mixes them)
- `--stops 30`: bigger maps
- `--generations 300 --pairs 12 --maps 24`: how long, how big the crowd is, how many maps each drives

## The files

- `hyperion_engine.py`: where the multiplies go (the same file is in Kepler and Hermes)
- `orion/routes.py`: maps, routes, the nearest-stop rule and 2-opt
- `orion/policy.py`: the dispatcher: the 12 things it looks at, and its network
- `orion/es.py`: evolution strategies
- `train.py`, `route.py`: training it, and seeing how it drives
- `tests/`: the checks (`.github/workflows/tests.yml` runs them on GitHub after every push)

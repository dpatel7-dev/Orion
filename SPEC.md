# Orion: the exact specification

## The dispatcher

Whenever a van has to choose, every place it could go next is one row of 16 numbers; one small network scores
every row, and the van goes to the best:

    16 → 32 (ReLU) → [32 joined with the 16 again = 48] → 1 score          560 weights (16×32 + 48×1)

Every candidate of every map in a batch is one row of one matrix, so a whole batch of vans choosing is two
multiplies (on Hyperion, int8). It starts as "nearer is better, don't go back to the depot until you have to,
waiting for a place to open counts as distance", so a new dispatcher drives like the nearest-stop rule.

The 16 numbers about each candidate (distances in "a typical hop is 0.5", times in hours):

| # | | # | |
|---|---|---|---|
| 0 | how far | 8 | it's the depot |
| 1 | its rank by distance (0 nearest, 1 furthest) | 9 | how crowded its corner is (mean distance to its 3 nearest other stops) |
| 2 | how much further than the nearest | 10 | heading away from the depot or back (cosine) |
| 3 | from there to the depot | 11 | hours until it closes, when the van would get there (0-4) |
| 4 | from here to the depot | 12 | hours the van would wait for it to open (0-4) |
| 5 | what it needs, as a share of a van | 13 | share of the van's day left after it, and back |
| 6 | what the van has left, as a share | 14 | this map has times at all |
| 7 | share of stops still to do | 15 | 1 |

Only allowed places are candidates: it fits in the van, the van gets there before it closes, and it can still
be back before the end of its day. The depot is a candidate when going back early could make sense (loads,
times, or more than one van).

## The maps it learns on (20 stops each, a mix of all four)

| Kind | What |
|---|---|
| `tsp` | stops in a unit square, one van, visit them all |
| `cvrp` | depot near the middle; each stop wants 1-9; a van holds 25-40; back to fill up |
| `deliveries` | as cvrp, plus 2-4 vans; a town about 25 km across at 25-35 km/h; windows opening 0-5 h into the day, 1, 2, 3 or 8 h wide; 3-9 min at each stop; vans back within 9 h |
| `warehouse` | 6-13 aisles up the map, cross-aisles at the front and back, the packing desk at the front left; each line wants 1-3 items; a cart holds 12-24 |

Real places (`plan.py deliveries`, `--places`): distances are great-circle × 1.3 (the bends in roads), in km.
Real shelves (`plan.py pick`): aisles 3 m apart and 30 m long (both can be changed); walking along aisles only.

## Learning

Evolution strategies, forward passes only: each generation, 12 pairs of dispatchers (the current one ±
0.05 × noise) drive the same 24 maps; the score is how much shorter than the nearest-stop rule (a stop left
out costs 4 × the furthest stop's distance from the depot); ranks, then Adam (learning rate 0.02).

| | Generations | Multiply-adds a generation | Where | Time |
|---|---|---|---|---|
| Base | 300 | 0.07 G (1,104 multiplies) | a computer (numpy: Hyperion's exact int8 maths) | about 1.4 s a generation: 7 min |
| Your town | +100 to +400 | about the same | the Arty (`--backend board --places`) | about 3.7 min a generation: 6-25 h |

Results after 300 generations (60 new maps of each kind): Orion alone is 9.6% (tsp), 9.8% (cvrp), 26.3%
(deliveries) and 2.2% (warehouse) shorter than the nearest-stop rule; repaired, 16.2%, 24.3%, 47.6%, 12.8%.

## Repairing (on the computer, after the dispatcher)

1. A plan that fails the check is replaced by the nearest-stop plan.
2. 2-opt on each trip: turn round any stretch that makes two legs cross, if every stop stays on time.
3. Up to 4 rounds of: fit in each left-out stop where it adds least distance and stays allowed; move each
   stop to wherever it costs least (in any trip, or a new trip); 2-opt again. Stop when a round gains nothing.
4. Check again (it must pass).

## The food drive (exact)

- **Need**: people × per_person, rounded up; nothing of an item that contains anything the household avoids.
- **Shares**: for each item, if there's enough, everyone gets their need; if not, everyone gets
  floor(supply × need ÷ total need), and the units left go one at a time to the lowest share so far (ties:
  the bigger household, then the order in the file). Checked: never more than there is, never more than
  needed, nothing avoided, nothing kept back, and no single unit could move to make it fairer.
- **Boxes**: ceil(units ÷ box_holds), at least 1.
- **Rota**: maximum flow (Edmonds-Karp) from volunteers (up to most_shifts each) to shifts (up to the people
  each needs). The smallest "most shifts for anyone" that still fills as many seats as possible; then as few
  people as possible at that most. Checked: no one in a shift they can't do, or more shifts than offered.
- **Routes**: drivers = the rota's people on the delivery shift who have a car; vans = drivers; every car is
  loaded to at most the smallest car's boxes; the day is the pantry's open to close hours.

## A crew's day of jobs (`orion/crew.py`, `plan.py jobs`)

**The rules** (`check()`, run on every plan): a job goes only to someone with its skill (an empty skill means
anyone); it starts at or after its window opens and ends by the time it closes; it starts only after every job
it comes after has ended (whoever did it); nobody does a job twice; and each person is back where they started
by the end of their day. Travel: great-circle distance × 1.3, at 30 km/h (`--kmh`). Jobs and people with no
place have no travel. A job's worth is 2^(priority − 1).

**The dispatcher:** the same network as for vans, 16 → 32 (ReLU) → [32 + the 16] → 1, 560 weights, scoring
each job the free person could do next. Its 16 numbers: travel there (÷ the median travel between places),
its rank among the choices, travel beyond the nearest, hours waiting before it can start, hours to spare
before it must end (÷ 4), how long it takes (÷ 2), priority ((p − 1) ÷ 4), 1 ÷ how many people could do it,
jobs still waiting on it (÷ 2), the share of their day left after it, hours they've worked against the
average (÷ 4), how wide its window is (÷ 4), the share of jobs left, its worth per hour, travel back home
from it, and 1. It starts as exactly the plain rule: the weights on the joined 16 are −1 (travel), −3
(waiting), −0.5 (spare time), +1.5 (priority), +1.5 (few others could), +0.6 (others wait on it), and the
hidden part's are 0.

**Planning:** whoever is free soonest chooses (the first person, on a tie). Someone with nothing they can do
waits if a job they could do is still waiting on others, and otherwise is done for the day. Every free
person's choices, across all the days being planned, are one multiply on Hyperion.

**Repairing:** jobs left out, the most important first, go into whichever person and position keeps every
rule with the least total travel. Up to 2 rounds. Then single jobs are moved within a person's day while that
cuts travel and keeps the rules.

**Value** (what learning goes by): the share of all jobs' worth that's done, less 0.03 × hours of travel per
person, less 0.02 × the spread (standard deviation) of hours worked.

**Made-up days:** 2-6 people and 10-35 jobs. Skills a-d (each person has each with 40%, at least one); 35%
of jobs need none. 85% of days have places (a town 8-30 km across, at 25-45 km/h). Days start at 7, 8, 8:30
or 9 and last 4, 6, 8 or 9 hours. Jobs take 15 min to 2 h, scaled so the day holds 60-140% of the crew's
hours. Half have windows (opening 7:00-15:00, the job's length plus 0.5-4 h wide). Priorities 1-5 (15%,
25%, 30%, 20%, 10%). 20% come after one earlier job.

**Learning:** evolution strategies, 12 pairs, σ 0.03, learning rate 0.004 (Adam), 24 made-up days a
generation, checked every 10 generations on the same 64 held-out days, the best saved (`runs/orion/crew.npz`).
Measured: on those 64 days the plain rule's value is 0.631. In 60-generation runs the trained dispatcher came
out between 0.624 and 0.633, so training is within about 1% of the rule so far.

## Files a run makes (never committed)

- `runs/orion/best.npz`, `last.npz` (+ `last.npz.es.npz`): `w1` (16×32), `w2` (48×1) float32, `__extra__` JSON
- From `hyperion-model-training`: `orion.npz` (the same format), read by `--resume` from `runs/orion/last.npz`
- `runs/orion/crew.npz` (the best crew dispatcher), `crew-last.npz` and its `.es.npz` (to carry on)

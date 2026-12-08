# Orion

Orion is Hyperion's model for **plans**: who goes where, who does what, in what order, and when. Its main
job is deliveries and logistics, but the same kind of thinking plans any day of work. It plans:

- **Deliveries**: several vans, each customer with a delivery window ("between 2 and 4"), boxes that have to
  fit in the van, minutes at each door, and everyone back before the end of the day. From a CSV of real
  places (latitude, longitude).
- **Warehouse picking**: the order to pick an order's shelves with a cart, walking only along the aisles.
- **A food drive, or any non-profit handing things out**: fair shares of what was donated (no one gets
  what they can't have: allergies, diet, faith), a volunteer rota, and delivery routes for the households
  that can't come, driven by the volunteers on the delivery shift.
- **Any crew's day of jobs**: people (or machines) with their own skills and hours, and jobs that each take a
  while, need a skill, have a window ("between 1 and 3"), matter more or less, and sometimes have to wait for
  other jobs ("paint the kitchen after the cabinets are in"). A repair firm's call-outs, a cleaning crew, home
  visits, setting up an event, a workshop's jobs. When there's too much to do, it fits in what matters most
  and tells you what's left out, and why.

## How Orion is different

- **Its plans are always allowed.** A van only ever chooses among places it can reach in time and has room
  for, and every plan is checked before you see it: every stop at most once, never late, never over a van's
  load, every van back in time. A stop that can't be reached in time is listed for you, never dropped quietly.
- **Learned, then repaired.** Orion's dispatcher (a small network that scores each place a van could go next)
  drives first; then the plan is repaired: each trip untangled, single stops moved to wherever they cost least,
  stops that were left out fitted in. You get whichever of Orion's and the ordinary rule's (both repaired) is
  shorter, so it's never worse than the ordinary way.
- **The fair parts are exact maths, not a guess.** The shares give everyone the same fraction of what they need,
  as much as there is, and the rota fills every seat that can be filled with nobody doing more shifts than they
  have to. Both are checked too. The same input always gives the same plan, and it can say why.
- **It learns your town on your desk.** It learns with forward passes only (evolution strategies), so it can
  carry on learning on the Arty on maps made of your own places (`train.py --places`).

On 60 new maps of each kind, 20 stops each, against always going to the nearest stop:

| | Nearest stop, repaired | Orion, repaired |
|---|---|---|
| deliveries (2-4 vans, delivery windows) | 42.8% shorter | **47.6% shorter** |
| vans that fill up | 20.3% shorter | **24.3% shorter** |
| visit them all | 16.8% shorter | 16.2% shorter |
| warehouse picking | 12.5% shorter | 12.8% shorter |

## Step by step

You need Python 3.9 or newer, and numpy.

1. **Get it.** In Terminal (Mac) or PowerShell (Windows):
   ```
   git clone https://github.com/dpatel7-dev/Orion
   cd Orion
   python3 -m pip install numpy
   ```
   (On Windows, type `py` instead of `python3`, here and below.)
2. **Check it works** (the tests, about 10 seconds):
   ```
   python3 -m unittest discover -s tests -v
   ```
3. **Try the examples** (they work before any training, with the ordinary rule):
   ```
   python3 plan.py deliveries examples/deliveries/stops.csv --vans 3 --van-holds 40 --start 9 --end 17
   python3 plan.py pick examples/warehouse/order.csv --cart 20
   python3 plan.py fooddrive examples/fooddrive
   python3 plan.py jobs examples/repairs/jobs.csv examples/repairs/people.csv
   python3 plan.py jobs examples/event/jobs.csv examples/event/people.csv
   ```
   The food drive saves its plan in `examples/fooddrive/plan/`: `boxes.csv` (what goes in each household's
   boxes), `rota.csv` (who works when) and `routes.csv` (who drives where, and when).
4. **Train Orion** (about 5 minutes):
   ```
   python3 train.py
   ```
   Every 10 generations it prints how much shorter its routes are than the nearest-stop rule's. It saves to
   `runs/orion/best.npz`, and `plan.py` uses it from then on.
5. **See how it does** on new maps, and draw one:
   ```
   python3 route.py
   python3 route.py --draw route.svg
   ```
6. **Your own work.** Copy an example and fill it in with your own places (latitude and longitude: right-click
   a place in Google Maps to copy them). For deliveries, the first row is where the vans start; `from` and `to`
   are the delivery window (leave them empty for "any time"); `minutes` is how long a stop takes.
7. **Learn your town, on the Arty** (put `hyperion-hardware` next to this folder first):
   ```
   python3 train.py --resume --backend board --places my-stops.csv --vans 3 --van-holds 40 --generations 400
   ```
   Every map is then your own depot with a random handful of your own stops, with their own windows.
   Your places never leave your computer.

## The food drive's files

| File | Columns |
|---|---|
| `pantry.csv` | name, lat, lon, open, close, box_holds (units a box holds) |
| `supplies.csv` | item, units (on hand), per_person (a week's need), contains (e.g. `peanuts; gluten`) |
| `households.csv` | name, people, pick_up (yes/no), avoid (e.g. `peanuts; dairy`), lat, lon, home_from, home_to |
| `volunteers.csv` | name, can_do (shifts, e.g. `sat sort; sat pack`), most_shifts, car_boxes (0 for no car) |
| `shifts.csv` | shift, people (how many it needs) |

The delivery drivers are the volunteers the rota puts on the shift with "deliver" in its name who have a car;
every car is loaded to at most the smallest car's boxes, so no car is ever overloaded.

## Where the multiplies happen

| `--backend` | What does the multiplies |
|---|---|
| `numpy` (the default) | Hyperion's maths on this computer: int8 in, int32 out, **exactly** what the chip gives |
| `fake` | the real command stream, answered by the pretend board in `hyperion-hardware/host` |
| `board` | the real Arty A7-100T, over USB |
| `float` | no Hyperion: ordinary float maths, to compare against |

## A crew's day of jobs

`plan.py jobs` takes two CSVs (copy one of the examples and fill it in):

| File | Columns |
|---|---|
| `jobs.csv` | job, minutes, skill (empty: anyone), from, to (its window; empty: any time), priority (1-5, 3 if empty), after (jobs that must be finished first, separated by `;`), lat, lon (where it is; empty for jobs with no travel, like a phone call) |
| `people.csv` | name, skills (separated by `;`), start, end (their day), lat, lon (where they start and end; empty for no travel) |

Whenever someone is free, Orion looks at every job they could do next. A job counts only if they have the
skill, the jobs it waits on are done, they'd finish inside its window, and they'd still be back before their
day ends. From those, Orion picks one. Afterwards, jobs that were left out are fitted in wherever they still
can be (the most important first), and each person's jobs are reordered to cut travel. You get:

```
Ana (heating, plumbing), 8:00-16:00:
    8:17- 9:17  Burst pipe at 9 Willow Ct              (plumbing; 17 min to get there; done by 11:00)
    9:30-11:00  No hot water at 22 Elm St              (heating; 13 min to get there)
...
Left out (move them to another day, or get someone who can):
   Gas boiler service at 5 Holly Rd         priority 3: nobody here can do gas

Done: 15 of 16 jobs, 94% of their worth; 3.4 hours of travel.
checked: only jobs people have the skill for, every job inside its window and after the jobs it waits on,
everyone back before their day ends
```

A job's worth doubles with each step of priority (priority 5 is worth 16 of priority 1), so when there's too
much to do, the important jobs go in first. `--out plan.csv` saves who does what, and when.

**Training it** (`python3 train.py --kind crew`, a few minutes) teaches the dispatcher on made-up days. It
starts out as exactly the plain rule (most important, most urgent, nearest, and fewest others able to do it,
first), and `plan.py` always uses whichever of the two plans is better. To be honest about it: on made-up
days so far, training changes the result by under 1% either way. The rule, the checks and the repairs do most
of the work.

## When the day changes (new with Nyx)

Something always comes up. Re-plan the rest of the day from the moment it changed: what's under way carries on
with whoever has it, everyone else starts from where they are once they're free, and everything not started yet
(and the new jobs) is planned again.

```
python3 plan.py jobs examples/repairs/jobs.csv examples/repairs/people.csv --at 11:30 \
    --add examples/repairs/urgent.csv --late "No hot water at 22 Elm St=45"
```

`--add` is a CSV of the jobs that came in (the same columns as the jobs); `--late "JOB=MINUTES"` says a job is
running over (as many as you like). New jobs are never planned before `--at`; a job running over pushes back
whatever that person had after it.

The same planner serves one person's errands and a company's whole field team: a day of 250 jobs and 30 people
plans in a few seconds on an ordinary computer, and 700 jobs and 100 people in under 15 (`tests/test_replan.py` and
`tests/test_big_days.py` check it). Fitting in what was left out only re-times the people a change touches (the
person and whoever waits on their jobs), so it gives exactly the plan that re-timing everyone gives, about 20 times
faster on a day that big.

## The files

- `orion/routes.py`: maps (deliveries, vans that fill up, visit them all, a warehouse; real places and shelves),
  the checks, the nearest-stop rule, and the repairs
- `orion/policy.py`: the dispatcher, and driving every map in a batch at once
- `orion/es.py`: evolution strategies
- `orion/fair.py`: fair shares and the volunteer rota, with their checks
- `orion/crew.py`: a crew's day of jobs: the rules, the timeline, the dispatcher for crews, repairs, why a job
  was left out
- `plan.py`: real work from CSVs; `train.py`, `route.py`: training, and seeing how it does
- `examples/`: a bakery's deliveries, a warehouse order, a food drive, a repair firm's day, setting up an event
- `SPEC.md`: the exact sizes, numbers and costs
- `hyperion_engine.py`: where the multiplies go (the same file is in Kepler, Hermes and Phaethon)

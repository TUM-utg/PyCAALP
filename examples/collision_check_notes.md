# Why P12 makes Assembly 2 infeasible with the `"notes"` check

P12 (1769115X) sits on the outside of Assembly 2. It is joined to two parts: 1769143X (joint J12) and 1885921X (joint J13). It should be easy to put on, yet the `"notes"` check rejects it every time, and no complete assembly sequence is left. This note explains how that happens, step by step. `collision_check_notes.py` prints all the numbers used here, and `collision_check_notes.png` draws them.

## 1. What really happens

When both neighbours are in place, P12 can still be moved in along many directions. Testing 400 directions evenly spread over a sphere on the STL files, moving P12 in 0.5 mm steps against both neighbours, 92 of them are free. They form a cone around world +z, so P12 can be put on from roughly above. That matches the picture.

So the geometry is fine. The rejection comes from how the DoF matrices describe this cone, and from how the check compares them.

## 2. What the JSON records

A DoF matrix only checks 6 directions per joint: ±x, ±y, ±z of that joint's own frame. For P12 the JSON gives:

| Joint | Free directions (joint frame) | Same direction in world coordinates |
|---|---|---|
| J12 | −x | (0.00, −1.00, 0.00) |
| J12 | −z | (−0.18, 0.00, 0.98) |
| J13 | +x | (−0.50, −0.12, 0.86) |
| J13 | −z | (0.84, −0.31, 0.44) |

Each joint is free in a wide cone of directions, but the matrix only records which of its 6 axis directions happen to fall inside that cone. The frames of J12 and J13 are tilted differently, so their axes point in different directions. The two cones overlap around world +z, but no axis of J12 coincides with an axis of J13. The closest pair is J12 −z and J13 +x, which are 21° apart. Both point roughly upwards, the way P12 really goes in.

J13 +x is free, but only just: moved along it, P12 slides along 1885921X, and the overlap of the two meshes stays below 0.13 mm³ (0.04 mm³ when assembled). An earlier version of the generator, which used FCL's penetration depth, called this a collision after 3.5 mm. That depth is not reliable on meshes, see `EXTENDING.md`.

## 3. How the check processes it

The new joint is the reference. When P12 is added through J12 while 1885921X is already in place, J12 is the reference and J13 is the other joint. The check then does three things.

### Step 1: convert J13's free directions to J12's frame

The code builds each joint's frame from three angles (acos of the diagonal of [u v w]), as the `"jms"` check does. These angle-based frames are not the joint frames of the JSON:

| Joint | Error of x, y, z axes |
|---|---|
| J12 | 170°, 100°, 80° |
| J13 | 28°, 111°, 109° |

So the converted directions are wrong before any comparison is made. For example, J13 +x in J12's frame:

| Frame used | J13 +x in J12's frame |
|---|---|
| Angle-based (the code) | (0.69, −0.59, −0.42) |
| Real frame R = [u v w] | (−0.12, −0.34, −0.93) |

With the real frame, J13 +x is almost J12's −z, (0, 0, −1). The 21° from section 2 is the angle between them.

### Step 2: turn each converted direction into "needed" axis directions

Every non-zero component counts as one direction the reference joint must offer, with the sign giving + or −. Even with the real frame:

- J13 +x → (−0.12, −0.34, −0.93) needs −x, −y and −z.
- J13 −z → (−0.31, 0.91, −0.29) needs −x, +y and −z.

Together, J13 needs 1 direction in + (y) and 3 in − (x, y, z).

### Step 3: compare the counts

J12 offers 0 directions in + and 2 in − (−x and −z). The check requires 0 ≥ 1 and 2 ≥ 3, so P12 is rejected.

With J13 as the reference instead, which happens when P12 is added through J13, the check requires 1 ≥ 2 and 1 ≥ 2. It is rejected again. This holds with the angle-based frames and with the real frames alike.

### Why counting cannot work

A direction between two axes has two or three non-zero components. The count reads it as "needs two or three separate freedoms", although it is a single movement. J13 +x is 21° away from a direction J12 offers, yet the count says it needs more than J12 has. The count also never checks which directions match. Two joints free along completely different directions pass if their numbers happen to be equal.

The question the check should answer is: **is there one direction that is free at all joints at the same time?** Counting cannot answer it, in any frame.

## 4. From one rejected part to "no feasible sequence"

P12 is rejected whenever both of its neighbours are already in place. Searching all reachable sets of placed parts, the largest set has 14 of the 15 parts, and P12 is always the one missing. Routes that place P12 earlier fail later, when its neighbours are checked. If they did not, a complete sequence would exist.

The `"jms"` check (the one used for the JMS paper) finds sequences (36,280 edges; the paper's 134,216 also count the edges of unreachable states), but not because it handles P12 correctly. It uses the same wrong frames, only the first column of the rotation, sometimes the other part's matrix, and it mixes rotation entries into the translations. Its result for P12 is a coincidence.

## 5. The check that makes sense: free directions on the meshes (`collision_method="directions"`)

Instead of 6 axis entries in a tilted frame, describe each joint by the set of world directions that are free:

1. **Fix one set of directions for all joints:** about 400, evenly spread, each with its opposite, plus the joint axes (tight pins only accept directions within a few degrees of their axis, which the evenly spread ones can miss).
2. **Test each direction on the STL files, once per joint:** move the part in 0.5 mm steps until it is clear, and test for overlap with FCL (the meshes are first shrunk by a small band, see `EXTENDING.md`). The partner's set is the mirror image (d free for p ⇔ −d free for q).
3. **Check:** free(P12) = free at J12 AND free at J13. The step is possible if any direction is left.

For P12 this leaves 92 of 400 directions, around world +z, so P12 is accepted, as the picture suggests. Nothing is converted between frames, and nothing is counted. Both joints are compared in the same directions, and directions between the axes are tested directly instead of being lost.

This is now `collision_method="directions"`, with `data/assembly_2/assembly_2_dfm.json`. The list there also has the joint axes, 490 directions in all. P12 has 112 of them free at both joints (the same 92 of the 400 sphere directions, plus 20 joint axes in that cone). Assembly 2 then has 109,672 edges. See "Collision check" in `EXTENDING.md`.

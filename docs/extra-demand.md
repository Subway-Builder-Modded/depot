# How extra demand points are added and distributed

[`DemandData.add_points()`](../src/depot/demand.py) adds special points of
interest (POIs) at supplied coordinates, then creates populations (`pops`)
connecting them to existing demand points. It chooses existing endpoints using
population-weighted distance decay. It does not generate random coordinates.

Each pop represents a group of people with a `residenceId`, `jobId`, and `size`.
For special demand, the job endpoint can represent a visitor destination such
as an airport or stadium, rather than literal employment. Adding these pops
increases demand; it does not transfer people out of existing pops.

## Inputs and capacity split

The method accepts one POI dictionary or a list of dictionaries. Existing demand
points must already be present. Coordinates use **[longitude, latitude]** in
decimal degrees; distance settings use **metres**.

| Field | Meaning / default |
| --- | --- |
| `type`, `name`, `location` | Required POI type, display name, and coordinates. Types come from [the taxonomy](../src/depot/special_demand_types.json). |
| `code` | Optional identifier; otherwise the name is used with spaces replaced by underscores. |
| `total_capacity` | Required number of people to allocate across both directions, before rounding or other limitations below. |
| `pop_size` | Required default group size. |
| `residential_split` | Fraction living at the POI and working elsewhere; defaults to `0.0`. Intended range: 0–1. |
| `required_locs` | Coordinates whose nearest existing points must supply one inbound pop each; defaults to an empty list. |
| `pop_size_req` | Group size for required locations; defaults to `pop_size`. |
| `pop_size_remain` | Group size for both automatically sampled directions; defaults to `pop_size`. |
| `exponent` | Distance decay power; if omitted or `None`, resolved by POI type. |
| `max_distance` | Optional distance beyond which automatic selection weights are divided by 10. |
| `merge_within` | Optional radius within which existing ordinary points are absorbed into the new POI. |

The point ID is `<type_code>_<identifier>`. The type code comes from the taxonomy,
or falls back to the uppercased type with spaces replaced by underscores. Use
unique identifiers: this method does not check for ID collisions.

For total capacity `C` and residential split `s`, the requested capacities are:

```text
resident_capacity = int(C * s)
job_capacity      = int(C - resident_capacity)
```

Inbound pops live at existing points and have their job at the POI. Outbound
pops live at the POI and have their job at an existing point. With the default
split, all new demand is inbound.

## Preparing existing endpoints

For each POI, the method measures great-circle distances to all existing points
using [`utils.haversine()`](../src/depot/utils.py), with Earth radius 6,371,000 m.
Distribution uses geographic distance, without road routing, travel time,
barriers, or a bounding-box filter.

If `merge_within` is supplied, ordinary existing points at distances less than or
equal to that radius are removed and their jobs, residents, and pop IDs are
added to the new POI. Their existing pops are redirected to the POI ID. Recognized
special points are excluded from merging. Distances are then recalculated for
the surviving points. Absorbed demand is **additional to** `total_capacity`;
it does not reduce the requested new demand.

Each `required_locs` coordinate is mapped to its nearest surviving existing
point using haversine distance. There is no proximity tolerance or deduplication:
several coordinates can select the same endpoint. Each selection receives one
inbound pop of size `pop_size_req`. These selected points are excluded from
automatic sampling in **both** directions.

Other recognized special demand points are also excluded from automatic
sampling. Recognition checks whether the prefix before the first underscore in
the point ID belongs to `self.special_demand_ids`, populated from the taxonomy.
This is an ID-based test, not a check of the point's display name or attributes.

## Gravity weights and probabilities

For each existing point `i`, let `d_i` be its distance from the POI, `R_i` its
current resident count, `J_i` its current job count, and `e` the decay exponent.
The two sets of unnormalized weights are:

```text
inbound_weight_i  = R_i / d_i**e   # existing residence -> POI job
outbound_weight_i = J_i / d_i**e   # POI residence -> existing job
```

Thus inbound demand favors points with more residents, while outbound demand
favors points with more jobs. These counts are taken after any merging and
before writing this POI's new pops. They stay fixed while sampling this POI.

The implementation applies these exclusions and distance adjustments:

1. Set resident and job counts to zero for required endpoints and recognized
   special points before calculating weights.
2. Force weights to zero at exactly zero distance, even when `e = 0`. Replace
   non-finite calculated weights with zero.
3. If `max_distance` is supplied, divide weights for `d_i > max_distance` by 10.
4. Set weights for `d_i > 200000` to zero. Exactly 200 km remains eligible.

Each direction is normalized separately:

```text
P_i = adjusted_weight_i / sum(adjusted_weights)
```

The `max_distance` penalty reduces an endpoint's weight to one tenth before
normalization; it does not impose a distance cutoff or guarantee that its final
probability is one tenth of the probability without the setting. For example,
if all eligible endpoints exceed `max_distance`, the common factor cancels and
their probabilities are unchanged. The 200 km cutoff is a hard limit for
automatic sampling.

Required endpoints bypass all these weight checks, including zero distance,
special-point exclusion, `max_distance`, and the 200 km cutoff. However, the
method still checks automatic weights before creating any new pops: if both
directions have no positive weights, it raises `ValueError("No points are within
200 km")`. This can happen even when points are nearby, because their counts
are zero or they have all been excluded, and also prevents required-only demand
in that situation. If only one direction has no weight, that direction's
automatic allocation is skipped.

### What the exponent changes

Larger exponents favor nearby endpoints more strongly. At equal resident/job
counts, a point twice as far away has `1 / 2**e` times the weight. An exponent of
zero removes distance decay, while the exclusions and distance penalties still
apply.

For example, with `e = 1`, three eligible inbound endpoints might have:

| Endpoint | Residents | Distance | Weight | Probability |
| --- | ---: | ---: | ---: | ---: |
| A | 1,000 | 1,000 m | 1.0 | 40% |
| B | 1,000 | 2,000 m | 0.5 | 20% |
| C | 2,000 | 2,000 m | 1.0 | 40% |

Here C's larger population exactly offsets its greater distance. If
`max_distance = 1500`, the weights become `1.0`, `0.05`, and `0.1`, giving
probabilities of approximately 86.96%, 4.35%, and 8.70%.

`get_exponent()` first looks for a direct type/subtype ID in
`self.special_demand_exp`, then its taxonomy category code, then defaults to
`1.0`. `_load_schema()` supplies these built-in values:

| Category codes | Exponent |
| --- | ---: |
| `AIR`, `EXT`, `HER` | 0.5 |
| `PORT` | 0.7 |
| `AMU`, `BTH`, `CUL`, `EVT`, `MUS`, `NAT`, `ZOO` | 1 |
| `AQU`, `GOV`, `MIL` | 1.2 |
| `HOS`, `PRK`, `SHP`, `SPO` | 1.5 |
| `LIB`, `REL`, `RST`, `UNI` | 2 |
| `SCH` | 2.5 |
| `CNV` | 3 |

Direct subtype overrides are `nature_park=1`, `lake=1.5`, `arena=1`,
`racetrack=1`, `sports_complex=1.1`, `sports_park=1.2`, and `stadium=1`.
An explicit POI `exponent` overrides this lookup.

## Sampling groups and accounting for capacity

Let `K` be the number of required coordinates, `q` be `pop_size_req`, and `m` be
`pop_size_remain`. The numbers of automatically sampled pops are:

```text
required_mass = K * q
n_inbound    = max(0, int((job_capacity - required_mass) / m))
n_outbound   = max(0, int(resident_capacity / m))
```

For each direction with positive total weight and a positive target count,
`np.random.choice(..., replace=True, p=normalized_weights)` independently draws
that many endpoint indices. Each draw creates a separate pop of size `m`.
Repeated draws can select the same point; identical commutes are not merged by
this method. There is no requirement to visit every eligible point, no balancing
pass, and no limit based on an endpoint's existing population or job count.

In the example above, 100 automatically sampled inbound pops have expected
counts of 40, 20, and 40 at A, B, and C before the distance penalty. Actual counts
fluctuate. Smaller group sizes produce more draws for the same capacity and
typically a closer match to the probability distribution. The method uses
NumPy's global random state; callers can seed it with `np.random.seed(...)` for
repeatability with the same inputs, ordering, and random-state usage.

With valid positive sizes and available endpoints, the newly allocated masses
are `K*q + n_inbound*m` inbound and `n_outbound*m` outbound. Fractional groups
are discarded, so actual new demand can fall short of `total_capacity`.
Required pops are always allocated in full: if their mass exceeds the job
capacity, automatic inbound allocation becomes zero, but the required mass can
still exceed the requested capacity. Missing weights in one direction can also
leave that direction unfilled. The method does not validate all documented
input constraints; callers should supply positive integer group sizes,
nonnegative capacity/exponent, and a split between 0 and 1.

## Writing results and processing multiple POIs

The method writes required inbound pops first, sampled inbound pops next, and
sampled outbound pops last. It appends each pop to `self["pops"]`, increments
the corresponding point resident/job counts, and records its ID at both
endpoints. New pops have `drivingSeconds=0` and `drivingDistance=0`; routing is a
separate operation through `calculate_routes()`.

POIs in a list are processed in order. Earlier POIs increase the counts on
existing endpoints, so later POIs use those increased counts as gravity weights.
New POI points themselves are appended to `self["points"]` only after the entire
list is processed, so they are unavailable as endpoints or merge targets within
that call. Merging also changes the surviving endpoint set for later POIs.
Consequently, input order can affect the result even with a fixed random seed.

The input dictionaries are updated with `point_id` and `pop_ids` and retained in
`self.added_special_demand_points` for schema output. `add_points()` changes data
in memory; call `save()` to write the demand file and, unless schemas are
disabled, the special-demand schemas. The operation is not transactional: an
error partway through can leave earlier mutations in place. In particular,
`merge_within` should leave at least one usable existing endpoint; removing all
points causes the subsequent array/distance processing to fail.

# Special demand types

Depot classifies a subset of demand points as **special demand** — points of
interest (POIs) such as airports, stadiums, hospitals, schools, and parks whose
travel does not look like ordinary residential–employment commuting. The set of
recognizable types is defined by a taxonomy file and consumed at runtime to
control how `DemandData` generates, scales, and serializes demand.

The taxonomy lives in
[`src/depot/special_demand_types.json`](../src/depot/special_demand_types.json).
How these types are turned into populations, and how those populations are
distributed, is described in [extra-demand.md](./extra-demand.md). This file
documents the taxonomy itself and what being a "recognized" special-demand type
does to a point.

## The taxonomy file

`special_demand_types.json` is versioned (currently `version` 5) and declares a
`types` array. Each entry has:

| Field | Meaning |
| --- | --- |
| `id` | The type identifier a mapper passes as a POI's `type`, e.g. `airport`, `sports_facility`, `stadium`. |
| `code` | A short, uppercase category code, e.g. `AIR`, `SPO`. Used to build point IDs and as the recognition key. |
| `label` | Human name, given per language under keys such as `__default__`, `ja`, `en`. |
| `description` | Same per-language shape; the `__default__` value is the fallback description. |
| `icon` | A display icon identifier (e.g. `plane`, `dumbbell`). |
| `sub_types` | Optional nested refinements. Each subtype has its own `id`, `label`, and a `metadata.classification`. |

A subtype inherits its parent's code when it declares none, so a subtype belongs
to the parent's category. For example, `stadium`, `arena`, and `baseball_field`
are subtypes of `sports_facility` (`SPO`). The `custom` type (`CUS`) is the
catch-all for points that fall outside the standard taxonomy and need no schema
change.

The file's `$schema` field names `special_demand_types.schema.json`; that schema
file is not shipped alongside the data file in this repository — only the JSON
data itself is required at runtime.

## How the schema is loaded

`DemandData._load_schema()` reads the taxonomy into several instance
dictionaries on construction:

- `special_demand_exp` — a code/type → distance-decay exponent map. It defaults
  to the built-in table below (overridable via the method's argument).
- `special_demand_codes` — maps every `id` (parent and subtype) to its code,
  e.g. `{"airport": "AIR", "stadium": "SPO", ...}`.
- `special_demand_descs` — the `__default__` description for each parent and
  subtype (subtypes fall back to the parent's classification text).
- `special_demand_types` — parent `id` → code.
- `special_demand_subtypes` — subtype `id` → parent `id`.
- `special_demand_labels` — code → a pluralized, titled label (built with the
  `inflect` library).
- `special_demand_ids` — the recognition set: code → list of `id`s that map to
  that code. This is the only dictionary used for the runtime "is this point
  special?" test.

## How recognition drives behavior

Recognition is an **ID-prefix test**: a point is treated as special demand when
the part of its point ID before the first underscore is a key of
`special_demand_ids`. Because point IDs are `<code>_<identifier>` (e.g.
`AIR_Kansai`), the prefix is always the category code. This is a test on the ID,
not on the point's display name, description, or any other attribute.

Being recognized as special demand has these effects:

1. **Excluded from gravity sampling.** In `add_points()`, existing endpoints
   whose ID prefix is a recognized special-demand code are removed from the
   automatic inbound/outbound sampling pool. `required_locs` endpoints and other
   recognized special points get their resident and job counts zeroed before the
   gravity weights are computed, so special-demand POIs do not route demand into
   one another.

2. **Excluded from merging.** When `merge_within` absorbs nearby ordinary points
   into a new POI, recognized special points are never absorbed; only ordinary
   existing points inside the radius are.

3. **Exempt from demand scaling.** During scaling, any pop whose `jobId` prefix
   is a recognized special-demand code is skipped, so scaling factors never
   change special-demand-driven pops.

4. **Distance-decay exponent.** The point's type selects a decay exponent `e`
   used when distributing pops; see below.

5. **Point-ID generation.** `add_points()` resolves the passed `type` to its
   code via `special_demand_codes` and builds the point ID as
   `<code>_<identifier>`. An unknown type falls back to the uppercased,
   underscored type name (e.g. `my_type`). This method does not detect ID
   collisions.

6. **Schema output.** When writing the special-demand points schema, added
   points are recorded as either a parent type or, if a subtype was used, as
   `type` = parent with a separate `sub_type` field.

7. **Existing-demand detection.** At construction, if any existing point's ID
   prefix is recognized, `has_existing_special_demand` is set. When true and
   schema checking is enabled, `DemandData` then requires the special-demand
   points and types schema files to exist.

## The distance-decay exponent

When generating pops, each POI spreads demand according to a gravity model whose
exponent `e` controls how strongly nearby endpoints are favored. Larger `e`
concentrates demand closer to the POI; `e = 0` removes distance decay (though the
exclusions and distance penalties in [extra-demand.md](./extra-demand.md) still
apply).

`get_exponent(poi_id)` resolves the exponent for the type a mapper supplied:

1. A direct match in `special_demand_exp` by `id` (parent or subtype) wins. This
   gives the subtype overrides `nature_park=1`, `lake=1.5`, `arena=1`,
   `racetrack=1`, `sports_complex=1.1`, `sports_park=1.2`, and `stadium=1`.
2. Otherwise the type's category code is looked up in `special_demand_exp`.
3. Otherwise the exponent defaults to `1.0`.

An explicit POI `exponent` passed to `add_points()` overrides this lookup.

The built-in category exponents are:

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

The `custom` type (`CUS`) has no entry and therefore defaults to `1.0`.

## Type catalogue

The taxonomy currently defines the following top-level types:

| Type `id` | Code | Exponent | Category |
| --- | --- | ---: | --- |
| `airport` | `AIR` | 0.5 | Transport / gateway |
| `outside_connection` | `EXT` | 0.5 | Boundary / virtual |
| `port` | `PORT` | 0.7 | Transport / ferry |
| `amusement_park` | `AMU` | 1 | Entertainment |
| `bathhouse` | `BTH` | 1 | Leisure |
| `cultural_center` | `CUL` | 1 | Culture |
| `museum` | `MUS` | 1 | Culture |
| `natural_feature` | `NAT` | 1 | Nature |
| `zoo` | `ZOO` | 1 | Nature / leisure |
| `events` | `EVT` | 1 | Temporal |
| `aquarium` | `AQU` | 1.2 | Culture / nature |
| `government_facility` | `GOV` | 1.2 | Employment |
| `military_base` | `MIL` | 1.2 | Employment |
| `hospital` | `HOS` | 1.5 | Services |
| `park` | `PRK` | 1.5 | Nature / leisure |
| `shopping_center` | `SHP` | 1.5 | Retail |
| `sports_facility` | `SPO` | 1.5 | Sport |
| `library` | `LIB` | 2 | Culture / education |
| `religious_institution` | `REL` | 2 | Culture |
| `resort` | `RST` | 2 | Leisure / stay |
| `university` | `UNI` | 2 | Education |
| `school` | `SCH` | 2.5 | Education |
| `convention_center` | `CNV` | 3 | Business / events |
| `custom` | `CUS` | 1.0 | Catch-all |

Many types carry `sub_types` (for example `sports_facility` has `stadium`,
`arena`, `baseball_field`, and others; `natural_feature` has `lake`, `mountain`,
`waterfall`, etc.). Pass a subtype's `id` as the POI `type` to record it as a
subtype in the points schema; the exponent then falls through to the category
unless a direct subtype override exists (see above). The complete, authoritative
list of types, subtypes, labels, descriptions, and classifications is the JSON
file itself.

## Caveats and conventions

- Recognition is purely by ID prefix. A point is not treated as special demand
  because of its name or attributes; it is special because its code prefix is in
  `special_demand_ids`.
- The taxonomy is a **recognition and classification mechanism, not a validator**.
  The runtime code does not check that a passed `type` is a known type before
  building a point; unknown types are handled with the uppercased-name fallback
  and are never recognized as special demand.
- Subtype and parent handling differ between the exponent lookup (which prefers a
  direct `id` match) and schema output (which stores subtypes under their parent
  with a separate `sub_type` field).
- Because recognition depends on `special_demand_ids`, which is populated from the
  taxonomy file, adding a new type to that file — without code changes — is enough
  to make points of that type recognized.

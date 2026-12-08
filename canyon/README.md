# Canyon Run — generated canyon demo

A single rendered frame from a canyon racing game whose world is **generated from a
seed** instead of modelled by hand. The canyon, rock colours, boulders, arch, sky and
lighting are all built in the browser when the page loads: there are no texture or
model files.

![Example frame](preview.jpg)

It opens as a frozen moment you can look around in, and the **Fly** button sends the ship
down the canyon. It isn't a playable game yet: you don't steer, and the gate count is a
placeholder.

## Run it

Open `canyon/index.html` from any static web server (it's plain HTML + ES modules, no
build step). On GitHub Pages it lives at `/canyon/` next to the main app.

- **New canyon** button (or the **N** key) generates a fresh canyon from a random seed.
- The seed is kept in the URL as `#seed-5eed142`, so a canyon can be shared or revisited.
- `?seed=0x5EED142` also works.

### Flying

**Fly** (or the **F** key, or Space) sends the ship down the canyon at 180 km/h along a racing
line. The line swings wide before each bend and cuts in toward the apex, climbs through the
two gates, and stays a few metres over the floor. The ship banks into the turns. After
about 800 m it starts again from the opening shot. **Pause** stops it where it is, and the
picture then refines like any still view.

- Untouched, the camera chases the ship, easing in from wherever it was.
- Drag while it flies and the camera keeps your angle, carried along with the ship.
  **Reset view** goes back to the chase.
- The timer counts up and the speed readout shows the real speed.
- The ship's dust trail stays where it was thrown up while the ship flies on. The floating
  dust moves along with the ship.
- The ship's shadow comes from the sharp shadow map, redrawn every frame while flying.
- Frame smoothing follows the ship's own motion, so the ship stays sharp.

Add `?fly=1` to start flying as soon as the canyon is ready, or `?speed=` to set the speed
in m/s.

### Camera (photo mode)

| | Touch | Mouse |
|---|---|---|
| Orbit around the ship | drag with one finger | drag |
| Zoom | pinch | scroll wheel |
| Pan | drag with two fingers | right-drag or Shift-drag |
| Make a plain drag pan instead of orbit | **Orbit / Pan** switch | **Orbit / Pan** switch or **P** |
| Back to the opening shot | **Reset view** button | **Reset view** button or **R** |

The camera can't pass through the canyon walls or floor: orbiting or zooming into rock
slides the camera in toward the ship, and panning stops at the rock surface. Panning stays
within about 150 m of the ship, enough to rise over the rim and look out across the land
beyond, and the camera can tilt up to about 40° above level (up at the rim, or into the sun). Frames are drawn only while the camera moves. The
resolution never changes mid-drag, and the camera's easing follows real time, so motion keeps
an even pace when frames are slow. While the camera moves, each frame is shifted by a fraction
of a pixel and blended with the frames before it (temporal anti-aliasing), so edges and fine
detail don't crawl or flicker. Shadows come from two maps: a wide one for the whole canyon,
drawn once, and a sharp one covering about 80 m around where the camera looks, redrawn only
when the camera has moved a few metres. The canyon is split into 100 m pieces, so pieces out
of view (or outside the sharp shadow map) are skipped. Add `?stats` to the URL to see how long moving frames take on your device.

When the camera stops, the picture refines over about half a second: 32 more frames are
drawn and averaged, each shifted by a fraction of a pixel (smooth edges) and lit from a
slightly different point on the sun's disc (soft shadow edges) and through a different
point of a small lens, which gives real depth of field: the ship (or, with it off screen, the
point you orbit around) stays sharp while nearer and farther rock softens. Touching the
screen drops straight back to single frames.

## How the frame is made

1. **Racing line**: a smooth curve built from a few seeded sine waves.
2. **Canyon walls**: every 2 m along the curve a cross-section is computed (floor,
   rubble slope, cliff walls with ledges, rim, plateau) and the slices are stitched into
   one mesh. The walls are shaped the way erosion shapes them: a seeded stack of hard and
   soft rock beds (hard beds stand out as cliff bands, soft beds wear back and undercut the
   hard bed above, at the same heights on both walls), vertical joints that split the walls
   into blocks 6–20 m wide with cracks between them, then noise for bulges and fluting.
   Alcoves (big rounded recesses sitting on a ledge) and rockfalls (a paler, freshly broken
   scar set back into the wall, with the fallen blocks heaped on the slope below, the biggest
   rolled furthest) are cut in along the canyon.
3. **Floor**: a winding dry wash (a flood channel about a metre deep) with pale dried
   mud, gravel and rounded river stones in it, and sand drifts piled against the bigger
   boulders with a tail downwind. Close up, the ground gets about 8,000 small 3D rock chips
   around the ship, plus gravel and stones in two sizes drawn by the shader (patchy, and
   thickest along the wash), each stone with its own colour, shape and contact shadow, fine
   wind ripples and blotchy colour on the bare sand.
4. **Rock shading**: one shader with colour bands by height, so rock layers line up across
   both walls; soft beds darker and shalier; dark, slightly glossy desert-varnish streaks
   hanging down from the rim and each ledge, each running a different length; patches of
   honeycomb weathering (shallow pits with thin ridges) low on the walls; sand on flats.
   Close to the camera it adds cracks (joints on walls, mud polygons in the wash) and
   grain. The noise behind it is computed once at start-up into a small tiling 3D texture
   (64³), so each pixel does a few texture lookups instead of working noise out every
   frame. Fine detail fades out where a pixel covers more rock than the detail's own size.
5. **Baked light**: computed once per canyon, in each 2 m cross-section: how much sky each
   point sees past the walls and ledges (deep floors and low walls get less ambient light),
   creases between neighbouring cross-sections, contact shadow under boulders, and sunlight
   bounced off the sunlit rock (the orange glow in a canyon's shadows; one bounce, scaled up
   to stand in for the rest). Stored per vertex, so it costs nothing per frame.
6. **Scatter**: boulders in three shapes (broken chunks, flat slabs fallen from the rock
   beds, flood-rounded stones) and pebbles, placed from the seed, drawn as instanced meshes.
7. **Plants**: desert scrub on the floor, rubble slopes and ledges, and junipers on ledges
   and the rim, placed on flat spots of the actual canyon mesh.
8. **Dust**: fine motes hanging in the air (they glow only where sunlight reaches them, most
   when looking toward the sun), a dust devil out on the floor ahead, and a billowing wake of
   dust behind the ship. Each dust point checks the sun's shadow map.
9. **The ship**: built from simple shapes, with painted panel seams, an orange racing
   stripe, dust on its underside, navigation lights, vents, an antenna, and heat shimmer
   rippling the picture behind the engines.
10. **The land beyond**: a plateau stretching to the horizon with flat-topped mesas in two
   tiers and taller buttes, fitted to the canyon's own rim, plus rock faces closing off the
   two ends of the canyon.
11. **Set pieces**: a natural arch and race gates at fixed distances ahead of the ship.
12. **Sky and light**: a simulated sky, a cloud layer, and a sun placed to light the outer
   wall of the bend. The clouds cast matching shadows on the rock (both come from the same
   function). The ship's reflections use the same generated sky.
13. **Atmosphere** (post-processing, from each pixel's depth): haze that turns from warm
   dust to pale blue-grey with distance, extra dust pooled low in the canyon, and light
   shafts: each view ray is checked against the sun's shadow map, so the dust glows where
   sunlight crosses it and stays dark in shade. The haze thins slowly enough that distant
   mesas show as pale silhouettes.
14. **Lens and film**: lens flare when the camera is in sunlight facing the sun, bloom on
   the bright parts, a radial speed blur, AgX tone mapping (a filmic curve with soft
   highlights), a gentle colour grade (cool shadows, warm highlights), darker corners and
   fine film grain.

The page downloads no textures, models or other assets: everything above is built from the
seed when the page loads (only the three.js library and two fonts are fetched).

The camera position is chosen automatically by searching the path for a good bend.

## Tuning parameters

Optional query parameters, e.g. `index.html?elev=30&az=35&exp=0.7`:

| Param | Meaning | Default |
|---|---|---|
| `seed` | world seed | `0x5EED142` |
| `elev`, `az` | sun elevation / angle from behind the camera (degrees) | 46, 50 |
| `exp` | exposure | 0.7 (0.62 with `tone=aces`) |
| `tone` | tone mapping: `agx`, `aces` (the old look) or `neutral` | agx |
| `fov` | camera field of view | 62 (84 in portrait) |
| `bloom`, `thresh` | glow strength / brightness threshold | 0.5, 2.4 |
| `blur` | radial speed blur | 0.045 |
| `bump` | rock surface detail strength | 1.1 |
| `turb`, `ray` | sky haze / blueness | 3.2, 2.4 |
| `fogd` | haze density | 0.0005 |
| `haze` | extra dust low in the canyon | 0.0016 |
| `shafts` | light-shaft strength (0 = off) | 0.09 |
| `clouds` | `0` for a clear sky | on |
| `cloudb` | cloud brightness | 2.6 |
| `far` | `0` hides the land beyond the rim | on |
| `stones` | number of small 3D rock chips around the ship | 8000 |
| `dust` | `0` turns off the floating dust, dust devil and ship's dust wake | on |
| `heat` | `0` turns off the heat shimmer behind the engines | on |
| `nearshadow` | half-size of the sharp shadow map around the camera, metres (0 = off) | 40 |
| `taa` | `0` turns off smoothing while the camera moves | on |
| `fly` | `1` starts flying as soon as the canyon is ready | off |
| `speed` | flying speed, m/s | 50 |
| `dof` | lens size for depth of field when still, metres (0 = off) | 0.05 |
| `flare` | lens flare strength (0 = off) | 0.15 |
| `vignette`, `grain`, `grade` | corner darkening / film grain / colour grade strength | 0.32, 0.035, 1 |
| `dpr` | render resolution multiplier | device, capped at 2 |
| `stats` | show frame times while the camera moves | off |
| `accum` | frames averaged when the camera stops (0 = off) | 32 |
| `penumbra` | sun radius for soft shadows, degrees (0 = hard) | 0.5 |
| `bake` | `0` turns baked light off | on |
| `ao`, `bounce` | strength of sky shadowing / bounce light | 0.55, 3.5 |
| `noise` | `live` works the rock noise out per pixel every frame (the old, slower way), to compare with `stats` | cached |

## Quick check

`node canyon/tools/check.cjs` loads the page in headless Chromium at a tiny size and tries
the camera controls (pan, the Pan switch, panning into a wall, orbit, reset, two-finger
touch), printing PASS/FAIL per step. It takes under half a minute.

## Screenshots

`node canyon/tools/render.cjs out.png "seed=0x2C0FFEE" 2` renders the page with headless
Chromium (needs Node and Playwright).

## Files

- `index.html` — page, HUD and styles
- `scene.js` — the generator and renderer
- `vendor/three/` — [three.js](https://threejs.org) r170 (MIT licence, see `vendor/three/LICENSE`)

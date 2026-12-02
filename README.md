# Flyover Studio ⛳

Turn **real golf courses** into faceless, narrated hole-flyover videos with course-management tips,
ready for YouTube Shorts, TikTok, Instagram Reels and Facebook Reels. **It costs $0 per video.**

```
real course name ──► OpenStreetMap hole layout (tees, fairways, greens, bunkers, water)
                 ──► USGS aerial photo of the course (real imagery, public domain)
                 ──► strategy engine: measures every hazard, picks the smart target, writes the script
                 ──► free AI voice (Piper) + captions + 3D flyover camera + strategy line + callouts
                 ──► MP4 (9:16 and 16:9) + thumbnail + ready-to-paste captions for every platform
```

Everything here is free: Python, ffmpeg, OpenStreetMap data, USGS imagery and Piper voices.
No paid APIs, subscriptions or stock footage.

---

## 1. One-time setup (≈10 minutes)

You need **Python 3.10+** and **ffmpeg**.

| | Install |
|---|---|
| macOS | `brew install python ffmpeg` |
| Windows | `winget install Python.Python.3.12 Gyan.FFmpeg` |
| Linux | `sudo apt install python3-pip ffmpeg` |

```bash
git clone <this repo> && cd flyover-studio
pip install -r requirements.txt

# Free, natural-sounding narrator voice (Piper, runs offline). Pick one:
python -m piper.download_voices en_US-ryan-high --download-dir voices      # calm male
# python -m piper.download_voices en_US-lessac-high --download-dir voices  # clear female
# python -m piper.download_voices en_GB-alan-medium --download-dir voices  # British male
```

Without a Piper voice the tool falls back to espeak (robotic, fine for drafts) or silent.

## 2. Make a video for a real course

**The one-liner:** give it a course and a hole.

```bash
python -m flyover make "Pebble Beach Golf Links" --hole 18 --review   # writes the script, you check it
python -m flyover make "Pebble Beach Golf Links" --hole 18 --handle @yourchannel   # renders it
```

The same steps, one at a time:

```bash
# 1) Download the course layout from OpenStreetMap
python -m flyover fetch "TPC Sawgrass"
#    -> courses/tpc_sawgrass.json   (add a town if the name is ambiguous: "Bay Tree Golf Myrtle Beach")

# 2) Generate the tips script for a hole, read it, and edit if you want
python -m flyover plan courses/tpc_sawgrass.json --hole 17
#    -> scripts/tpc_sawgrass_h17.yaml   (plain text, edit any line)

# 3) Render
python -m flyover build courses/tpc_sawgrass.json --hole 17 --handle @yourchannel
#    -> out/tpc_sawgrass/hole17_vertical.mp4   (Shorts / TikTok / Reels / FB Reels)
#       out/tpc_sawgrass/hole17_thumb.jpg      (YouTube thumbnail)
#       out/tpc_sawgrass/hole17_post.txt       (titles, captions, hashtags per platform)

# A whole course in one go, both shapes (18 Shorts + 18 long-form clips):
python -m flyover build courses/tpc_sawgrass.json --hole all --format vertical horizontal
```

Useful options:

| Option | What it does |
|---|---|
| `--driver 250` | Tailor strategy to your audience's driver carry (default 230 yds = mid-handicap) |
| `--music track.mp3` | Mix royalty-free music under the voice (see the playbook for free sources) |
| `--imagery painted` | Stylized map instead of the aerial photo (for courses outside the US) |
| `--background earth.mp4` | Put the voice, captions and callouts over your own Google Earth Studio flyover |
| `--scale 0.5` | Fast half-resolution preview |
| `--terrain off` | Skip 3D terrain and use the faster flat renderer |
| `--no-sfx` | No ambience or shot sounds |
| `--voice voices/x.onnx` | Choose a specific Piper voice |

Try it offline with the fictional demo course: `python -m flyover build courses/sample_links.json --hole 1`

## 3. Where the data comes from (and why it's free and legal to use)

* **Hole layouts: OpenStreetMap** (ODbL licence). Free for commercial use **with credit**. The video shows
  "Map data © OpenStreetMap contributors" on screen, and the posting text includes it too. Keep it.
* **Aerial photos: USGS NAIP** (National Agriculture Imagery Program). This is a US Government work in the
  **public domain**. It covers the continental US. For courses elsewhere, use `--imagery painted`.
* **Elevation: USGS 3DEP** (public domain), with **AWS Terrain Tiles** (open data) as the fallback.
  Used for the real 3D terrain, plus trees placed from the photo and from OpenStreetMap.
* **Sound:** ambience, swing and landing sounds are synthesized in code, so there's nothing to license.
* **Voice: Piper** (open source, offline). Voices are free to use; check each voice's model card
  (most are CC-BY or MIT-style).

**Check the data quality for each course.** Many famous and public courses are mapped hole-by-hole in
OpenStreetMap, but some aren't (or have no bunkers mapped). The tool warns you when a hole has no hazards
mapped. Pick a different course, or map it yourself for free at openstreetmap.org; the iD editor takes
about 20 minutes per course and helps everyone. Always read the generated script before posting: you're
the caddie, and the tool drafts for you.

## 4. Premium look: Google Earth Studio (also free)

For true 3D terrain flyovers, render the camera move in
[Google Earth Studio](https://earth.google.com/studio/) (free, browser-based, needs a Google account).
Then let this tool add the voice, captions, tips and branding:

```bash
python -m flyover build courses/pebble.json --hole 7 --background ~/Downloads/pebble_7_earth.mp4
```

Google requires visible "Google Earth" attribution on Earth Studio footage. If the filename contains
"earth", the tool adds it automatically. Read Google's current Earth Studio terms before you monetize.

## Project layout

```
flyover/osm.py        real course download (Nominatim + Overpass)
flyover/strategy.py   hazard measurement, target selection, script writing
flyover/texture.py    USGS aerial photo / painted map ground textures
flyover/terrain.py    real elevation (USGS 3DEP / AWS Terrain Tiles)
flyover/render3d.py   OpenGL terrain + 3D trees renderer
flyover/render.py     camera, tracer, overlays, captions, ffmpeg encode, thumbnails
flyover/sfx.py        generated ambience and shot sounds
flyover/voice.py      Piper / espeak / silent narration
flyover/posting.py    per-platform titles, captions, hashtags
docs/PLAYBOOK.md      channel growth plan: niches, posting schedule, monetization
```
